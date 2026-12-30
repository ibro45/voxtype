//! Silero VAD speech gate for native Parakeet live streaming.
//!
//! Keeps silence away from the 0.6B Conformer encoder so always-on live toggle
//! dictation stays near 0% CPU during pauses and isolates each spoken utterance
//! under its own `segment_id`. Reuses `voxasr::silero_vad::SileroVad` (pure
//! Rust, zero extra crates).

use super::native::diff_cumulative;
use super::{SegmentId, StreamingEvent};
use crate::error::TranscribeError;
use std::collections::VecDeque;
use voxasr::silero_vad::{SileroState, SileroVad, WINDOW_SAMPLES};

/// 24 × 32 ms = 768 ms pre-roll so word onsets are never clipped.
pub const PRE_ROLL_FRAMES: usize = 24;
/// 2 × 32 ms = 64 ms consecutive frames above `threshold` to enter speaking.
pub const ONSET_FRAMES: usize = 2;
/// 16 × 32 ms = 512 ms consecutive quiet frames to close an utterance.
pub const SILENCE_HANGOVER_FRAMES: usize = 16;
/// 625 × 32 ms = 20 s of continuous speech switches to the soft endpoint.
pub const SOFT_CAP_FRAMES: usize = 625;
/// 4 × 32 ms = 128 ms quiet closes an aged segment cleanly instead of splitting a word.
pub const SOFT_QUIET_FRAMES: usize = 4;
/// 938 × 32 ms = 30 s hard ceiling on a single uninterrupted speech segment.
pub const HARD_CAP_FRAMES: usize = 938;

/// Trait abstraction over `voxasr::ParakeetStream` so the gate state machine
/// can be thoroughly unit-tested without loading Parakeet weights.
pub trait StreamSink {
    fn feed(&mut self, samples: &[f32]) -> Result<Option<String>, TranscribeError>;
    fn flush(&mut self) -> Result<String, TranscribeError>;
}

struct ActiveSegment<S> {
    id: SegmentId,
    stream: S,
    emitted: String,
    speech_frames: usize,
    quiet_frames: usize,
}

enum State<S> {
    Idle {
        pre_roll: VecDeque<[f32; WINDOW_SAMPLES]>,
        onset_streak: usize,
    },
    Speaking(ActiveSegment<S>),
}

/// Frame-accurate Silero VAD gate wrapping a streaming recognizer factory.
pub struct SileroStreamGate<S, F, V> {
    threshold: f32,
    quiet_threshold: f32,
    next_segment_id: SegmentId,
    emitted_any_segment: bool,
    pending: Vec<f32>,
    state: State<S>,
    open_stream: F,
    score_frame: V,
}

impl<S, F, V> SileroStreamGate<S, F, V>
where
    S: StreamSink,
    F: FnMut() -> Result<S, TranscribeError>,
    V: FnMut(&[f32; WINDOW_SAMPLES]) -> f32,
{
    pub fn new(threshold: f32, open_stream: F, score_frame: V) -> Self {
        let threshold = threshold.clamp(0.0, 1.0);
        let quiet_threshold = (threshold - 0.15).max(0.15);
        Self {
            threshold,
            quiet_threshold,
            next_segment_id: 0,
            emitted_any_segment: false,
            pending: Vec::with_capacity(WINDOW_SAMPLES * 2),
            state: State::Idle {
                pre_roll: VecDeque::with_capacity(PRE_ROLL_FRAMES),
                onset_streak: 0,
            },
            open_stream,
            score_frame,
        }
    }

    /// Feed arbitrary-sized 16 kHz mono PCM chunks and emit streaming events.
    pub fn push_chunk(
        &mut self,
        chunk: &[f32],
        emit: &mut impl FnMut(StreamingEvent) -> bool,
    ) -> Result<bool, TranscribeError> {
        self.pending.extend_from_slice(chunk);
        let mut offset = 0;
        while self.pending.len() - offset >= WINDOW_SAMPLES {
            let mut frame = [0.0f32; WINDOW_SAMPLES];
            frame.copy_from_slice(&self.pending[offset..offset + WINDOW_SAMPLES]);
            offset += WINDOW_SAMPLES;
            if !self.process_frame(frame, emit)? {
                self.pending.drain(..offset);
                return Ok(false);
            }
        }
        if offset > 0 {
            self.pending.drain(..offset);
        }
        Ok(true)
    }

    /// Flush any active segment on graceful EOF. Idle sessions emit nothing extra.
    pub fn finish(
        &mut self,
        emit: &mut impl FnMut(StreamingEvent) -> bool,
    ) -> Result<(), TranscribeError> {
        if let State::Speaking(mut seg) = std::mem::replace(
            &mut self.state,
            State::Idle {
                pre_roll: VecDeque::with_capacity(PRE_ROLL_FRAMES),
                onset_streak: 0,
            },
        ) {
            if !self.pending.is_empty() {
                let tail = std::mem::take(&mut self.pending);
                if let Some(cumulative) = seg.stream.feed(&tail)? {
                    if !self.emit_delta(&mut seg, cumulative, false, emit) {
                        return Ok(());
                    }
                }
            }
            self.flush_segment(seg, emit)?;
        } else {
            self.pending.clear();
        }
        Ok(())
    }

    fn process_frame(
        &mut self,
        frame: [f32; WINDOW_SAMPLES],
        emit: &mut impl FnMut(StreamingEvent) -> bool,
    ) -> Result<bool, TranscribeError> {
        let prob = (self.score_frame)(&frame);
        match &mut self.state {
            State::Idle {
                pre_roll,
                onset_streak,
            } => {
                if pre_roll.len() == PRE_ROLL_FRAMES {
                    pre_roll.pop_front();
                }
                pre_roll.push_back(frame);
                if prob >= self.threshold {
                    *onset_streak += 1;
                } else {
                    *onset_streak = 0;
                }
                if *onset_streak >= ONSET_FRAMES {
                    let buffered: Vec<[f32; WINDOW_SAMPLES]> = pre_roll.drain(..).collect();
                    let stream = (self.open_stream)()?;
                    self.next_segment_id += 1;
                    let mut seg = ActiveSegment {
                        id: self.next_segment_id,
                        stream,
                        emitted: String::new(),
                        speech_frames: buffered.len(),
                        quiet_frames: 0,
                    };
                    let mut combined = Vec::with_capacity(buffered.len() * WINDOW_SAMPLES);
                    for f in &buffered {
                        combined.extend_from_slice(f);
                    }
                    if let Some(cumulative) = seg.stream.feed(&combined)? {
                        if !self.emit_delta(&mut seg, cumulative, false, emit) {
                            self.state = State::Speaking(seg);
                            return Ok(false);
                        }
                    }
                    self.state = State::Speaking(seg);
                }
                Ok(true)
            }
            State::Speaking(_) => {
                let State::Speaking(mut seg) = std::mem::replace(
                    &mut self.state,
                    State::Idle {
                        pre_roll: VecDeque::with_capacity(PRE_ROLL_FRAMES),
                        onset_streak: 0,
                    },
                ) else {
                    unreachable!()
                };
                seg.speech_frames += 1;
                if prob < self.quiet_threshold {
                    seg.quiet_frames += 1;
                } else {
                    seg.quiet_frames = 0;
                }

                if let Some(cumulative) = seg.stream.feed(&frame)? {
                    if !self.emit_delta(&mut seg, cumulative, false, emit) {
                        self.state = State::Speaking(seg);
                        return Ok(false);
                    }
                }

                let pause_end = seg.quiet_frames >= SILENCE_HANGOVER_FRAMES;
                let soft_end =
                    seg.speech_frames >= SOFT_CAP_FRAMES && seg.quiet_frames >= SOFT_QUIET_FRAMES;
                let hard_end = seg.speech_frames >= HARD_CAP_FRAMES;

                if pause_end || soft_end || hard_end {
                    let cont = self.flush_segment(seg, emit)?;
                    if !cont {
                        return Ok(false);
                    }
                    // On a hard cap while the user is still speaking, seed the next
                    // segment immediately so speech isn't dropped at the boundary.
                    if hard_end && prob >= self.quiet_threshold {
                        if let State::Idle { onset_streak, .. } = &mut self.state {
                            *onset_streak = ONSET_FRAMES.saturating_sub(1);
                        }
                    }
                } else {
                    self.state = State::Speaking(seg);
                }
                Ok(true)
            }
        }
    }

    fn format_text(&self, raw: &str) -> String {
        let trimmed = raw.trim_start();
        if trimmed.is_empty() {
            return String::new();
        }
        if self.emitted_any_segment {
            format!(" {trimmed}")
        } else {
            trimmed.to_string()
        }
    }

    fn emit_delta(
        &self,
        seg: &mut ActiveSegment<S>,
        raw_cumulative: String,
        is_final: bool,
        emit: &mut impl FnMut(StreamingEvent) -> bool,
    ) -> bool {
        let next = self.format_text(&raw_cumulative);
        let (bs, suffix) = diff_cumulative(&seg.emitted, &next);
        if !is_final && bs == 0 && suffix.is_empty() {
            return true;
        }
        let ev = if is_final {
            if bs == 0 {
                StreamingEvent::Final {
                    text: suffix,
                    segment_id: seg.id,
                }
            } else {
                StreamingEvent::Replace {
                    backspace: bs,
                    text: suffix,
                    segment_id: seg.id,
                }
            }
        } else if bs == 0 {
            StreamingEvent::Partial {
                text: suffix,
                segment_id: seg.id,
            }
        } else {
            StreamingEvent::RevisePartial {
                backspace: bs,
                text: suffix,
                segment_id: seg.id,
            }
        };
        seg.emitted = next;
        emit(ev)
    }

    fn flush_segment(
        &mut self,
        mut seg: ActiveSegment<S>,
        emit: &mut impl FnMut(StreamingEvent) -> bool,
    ) -> Result<bool, TranscribeError> {
        let final_raw = seg.stream.flush()?;
        let final_trimmed = final_raw.trim().to_string();
        let cont = self.emit_delta(&mut seg, final_trimmed.clone(), true, emit);
        if !final_trimmed.is_empty() {
            self.emitted_any_segment = true;
        }
        Ok(cont)
    }
}

/// Real `voxasr::SileroVad` scorer keeping LSTM state across 32 ms frames.
pub fn make_silero_scorer(
    vad: std::sync::Arc<SileroVad>,
) -> impl FnMut(&[f32; WINDOW_SAMPLES]) -> f32 {
    let mut state = SileroState::new();
    move |frame| vad.step(&mut state, frame)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    struct FakeStream {
        fed: Rc<Cell<usize>>,
        script_partial: String,
        script_final: String,
        emitted_once: bool,
    }

    impl StreamSink for FakeStream {
        fn feed(&mut self, samples: &[f32]) -> Result<Option<String>, TranscribeError> {
            self.fed.set(self.fed.get() + samples.len());
            if !self.emitted_once && !self.script_partial.is_empty() {
                self.emitted_once = true;
                return Ok(Some(self.script_partial.clone()));
            }
            Ok(None)
        }

        fn flush(&mut self) -> Result<String, TranscribeError> {
            Ok(self.script_final.clone())
        }
    }

    fn frame(val: f32) -> Vec<f32> {
        vec![val; WINDOW_SAMPLES]
    }

    #[test]
    fn silence_never_opens_stream_or_emits_events() {
        let opens = Rc::new(Cell::new(0usize));
        let opens_c = opens.clone();
        let mut gate = SileroStreamGate::new(
            0.5,
            move || {
                opens_c.set(opens_c.get() + 1);
                Ok(FakeStream {
                    fed: Rc::new(Cell::new(0)),
                    script_partial: "nope".into(),
                    script_final: "nope".into(),
                    emitted_once: false,
                })
            },
            |_| 0.05,
        );
        let mut events = Vec::new();
        for _ in 0..100 {
            gate.push_chunk(&frame(0.0), &mut |e| {
                events.push(e);
                true
            })
            .unwrap();
        }
        gate.finish(&mut |e| {
            events.push(e);
            true
        })
        .unwrap();
        assert_eq!(opens.get(), 0);
        assert!(events.is_empty());
    }

    #[test]
    fn pause_finalizes_segment_and_adds_inter_segment_space() {
        let opens = Rc::new(Cell::new(0usize));
        let opens_c = opens.clone();
        let mut gate = SileroStreamGate::new(
            0.5,
            move || {
                let n = opens_c.get() + 1;
                opens_c.set(n);
                let text = if n == 1 { "Hello." } else { "World." };
                Ok(FakeStream {
                    fed: Rc::new(Cell::new(0)),
                    script_partial: text.into(),
                    script_final: text.into(),
                    emitted_once: false,
                })
            },
            |f| f[0],
        );

        let mut events = Vec::new();
        let mut push = |v: f32, n: usize| {
            for _ in 0..n {
                gate.push_chunk(&frame(v), &mut |e| {
                    events.push(e);
                    true
                })
                .unwrap();
            }
        };

        push(0.1, 3);
        push(0.9, 3);
        push(0.1, SILENCE_HANGOVER_FRAMES);
        push(0.9, 3);
        gate.finish(&mut |e| {
            events.push(e);
            true
        })
        .unwrap();

        assert_eq!(opens.get(), 2);
        assert!(matches!(
            &events[0],
            StreamingEvent::Partial { text, segment_id: 1 } if text == "Hello."
        ));
        assert!(matches!(
            &events[1],
            StreamingEvent::Final { text, segment_id: 1 } if text.is_empty()
        ));
        assert!(matches!(
            &events[2],
            StreamingEvent::Partial { text, segment_id: 2 } if text == " World."
        ));
        assert!(matches!(
            &events[3],
            StreamingEvent::Final { text, segment_id: 2 } if text.is_empty()
        ));
    }

    #[test]
    fn hard_cap_flushes_and_rolls_to_next_segment() {
        let opens = Rc::new(Cell::new(0usize));
        let opens_c = opens.clone();
        let mut gate = SileroStreamGate::new(
            0.5,
            move || {
                let n = opens_c.get() + 1;
                opens_c.set(n);
                Ok(FakeStream {
                    fed: Rc::new(Cell::new(0)),
                    script_partial: String::new(),
                    script_final: format!("seg{n}"),
                    emitted_once: false,
                })
            },
            |_| 0.9,
        );

        let mut events = Vec::new();
        for _ in 0..(HARD_CAP_FRAMES + 5) {
            gate.push_chunk(&frame(0.9), &mut |e| {
                events.push(e);
                true
            })
            .unwrap();
        }
        gate.finish(&mut |e| {
            events.push(e);
            true
        })
        .unwrap();

        assert_eq!(opens.get(), 2);
        assert!(matches!(
            &events[0],
            StreamingEvent::Final { text, segment_id: 1 } if text == "seg1"
        ));
        assert!(matches!(
            &events[1],
            StreamingEvent::Final { text, segment_id: 2 } if text == " seg2"
        ));
    }

    #[test]
    fn soft_cap_ends_aged_segment_on_brief_pause() {
        let opens = Rc::new(Cell::new(0usize));
        let opens_c = opens.clone();
        let mut gate = SileroStreamGate::new(
            0.5,
            move || {
                opens_c.set(opens_c.get() + 1);
                Ok(FakeStream {
                    fed: Rc::new(Cell::new(0)),
                    script_partial: String::new(),
                    script_final: "long".into(),
                    emitted_once: false,
                })
            },
            |f| f[0],
        );

        let mut events = Vec::new();
        for _ in 0..(SOFT_CAP_FRAMES + 2) {
            gate.push_chunk(&frame(0.9), &mut |e| {
                events.push(e);
                true
            })
            .unwrap();
        }
        assert!(events.is_empty());
        for _ in 0..SOFT_QUIET_FRAMES {
            gate.push_chunk(&frame(0.1), &mut |e| {
                events.push(e);
                true
            })
            .unwrap();
        }
        assert_eq!(events.len(), 1);
        assert!(matches!(
            &events[0],
            StreamingEvent::Final { text, segment_id: 1 } if text == "long"
        ));
    }

    #[test]
    fn append_only_updates_never_emit_backspaces() {
        struct AppendStream {
            step: usize,
        }
        impl StreamSink for AppendStream {
            fn feed(&mut self, _samples: &[f32]) -> Result<Option<String>, TranscribeError> {
                self.step += 1;
                match self.step {
                    1 => Ok(Some("Hello".into())),
                    2 => Ok(Some("Hello world".into())),
                    3 => Ok(Some("Hello world today.".into())),
                    _ => Ok(None),
                }
            }
            fn flush(&mut self) -> Result<String, TranscribeError> {
                Ok("Hello world today.".into())
            }
        }

        let mut gate = SileroStreamGate::new(0.5, || Ok(AppendStream { step: 0 }), |_| 0.9);
        let mut events = Vec::new();
        for _ in 0..8 {
            gate.push_chunk(&frame(0.9), &mut |e| {
                events.push(e);
                true
            })
            .unwrap();
        }
        gate.finish(&mut |e| {
            events.push(e);
            true
        })
        .unwrap();

        assert!(!events.is_empty());
        for ev in &events {
            assert!(
                !matches!(
                    ev,
                    StreamingEvent::RevisePartial { .. } | StreamingEvent::Replace { .. }
                ),
                "unexpected backspace event: {ev:?}"
            );
        }
    }
}
