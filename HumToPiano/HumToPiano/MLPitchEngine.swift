import Foundation

/// Which engine detected the pitch in a given frame.
enum PitchEngineKind: Sendable {
    case ml
    case autocorrelation

    var displayName: String {
        switch self {
        case .ml: return "Smart detection (ML)"
        case .autocorrelation: return "Autocorrelation"
        }
    }
}

/// One pitch-detection frame, timed relative to the start of the recording.
/// result == nil means no pitch was detected in this frame (silence/noise).
/// `stored` keeps the raw pitch/confidence for the global segmentation
/// on stop, including ML pitch when confidence is below the voiced gate.
struct PitchFrame: Sendable {
    var timeOffset: TimeInterval
    var result: PitchResult?
    var engine: PitchEngineKind
    var stored: StoredPitchFrame
}

/// ML-based pitch-detection engine: the SwiftF0 model in pure Swift
/// (SwiftF0Model.swift, no external dependencies) running on device.
///
/// The input is 16 kHz mono audio. The model returns a pitch and a confidence for each
/// frame of 256 samples (16 ms), with a lookahead of 10 frames —
/// so a frame is only "final" once there is another 160 ms of audio after it. The frame
/// timestamps are the true audio time, so note durations
/// stay musical despite the display delay.
///
/// Hybrid with the existing autocorrelation: SwiftF0 is limited to about 2,094 Hz,
/// so whistling above that is detected by autocorrelation (up to 3,500 Hz), including
/// a correction for when the model confidently reports an octave too low.
/// If the model fails at runtime, the engine switches on its own to autocorrelation
/// only — the app keeps working as usual.
///
/// All internal state is accessed only from one serial queue; inference does not run on
/// the main thread or on the audio thread.
final class MLPitchEngine: @unchecked Sendable {
    static let sampleRate = 16_000.0
    private static let hop = 256
    private static let lookaheadFrames = 10
    private static let leftFrames = 11
    private static let fmin: Float = 46.875
    private static let fmax: Float = 2_093.75
    /// Below this peak in a frame, confidence is reset to zero (digital silence confuses the model).
    private static let silencePeak: Float = 1e-3
    /// Energy gate on the frame itself before using the autocorrelation fallback,
    /// so a window containing a previous note does not "fill" a gap between notes.
    private static let fallbackPeakGate: Float = 0.008

    private let queue = DispatchQueue(label: "humtopiano.mlpitch", qos: .userInitiated)
    private let model: SwiftF0Model

    // Streaming state — accessed only from within queue.
    private var buffer: [Float] = []
    private var baseFrame = 0
    private var emittedFrames = 0
    private var failed = false
    private var failureReported = false

    init() throws {
        do {
            model = try SwiftF0Model()
        } catch {
            throw MLPitchError.modelNotFound
        }
    }

    enum MLPitchError: Error {
        case modelNotFound
        case unexpectedOutput
    }

    /// Reset before a new recording.
    func reset() {
        queue.sync {
            buffer = []
            baseFrame = 0
            emittedFrames = 0
            // failed stays: if the model failed once, don't keep retrying.
        }
    }

    /// Pushes a chunk of audio (16 kHz mono). The callback returns with the frames
    /// that have matured, and whether the model has now failed and we switched to the fallback.
    func push(samples: [Float],
              onFrames: @escaping @Sendable ([PitchFrame], Bool) -> Void) {
        queue.async { [self] in
            buffer.append(contentsOf: samples)
            let frames = emit(final: false)
            onFrames(frames, consumeFailureFlag())
        }
    }

    /// Closes the stream and returns the last frames, synchronously
    /// (called from the main thread when recording stops, after all the pushes).
    func flushSync() -> (frames: [PitchFrame], failedNow: Bool) {
        queue.sync {
            let frames = emit(final: true)
            return (frames, consumeFailureFlag())
        }
    }

    private func consumeFailureFlag() -> Bool {
        if failed && !failureReported {
            failureReported = true
            return true
        }
        return false
    }

    // MARK: - Emitting frames

    private func emit(final: Bool) -> [PitchFrame] {
        let first = emittedFrames - baseFrame
        var available = buffer.count / Self.hop
        if final && baseFrame == 0 && available == 0 && !buffer.isEmpty {
            available = 1
        }
        let last = final ? available : available - Self.lookaheadFrames
        guard last > first else {
            if final { buffer = [] }
            return []
        }

        var frames: [PitchFrame] = []
        frames.reserveCapacity(last - first)

        if failed {
            // Full fallback: autocorrelation on a window ending at the end of each frame.
            for index in first..<last {
                frames.append(autocorrelationFrame(index: index))
            }
        } else {
            do {
                let (pitch, confidence) = try runModel(audio: buffer)
                for index in first..<last {
                    frames.append(hybridFrame(index: index,
                                              pitch: pitch, confidence: confidence))
                }
            } catch {
                failed = true
                for index in first..<last {
                    frames.append(autocorrelationFrame(index: index))
                }
            }
        }

        emittedFrames += last - first
        if final {
            buffer = []
            baseFrame = emittedFrames
        } else {
            let keep = max(0, emittedFrames - Self.leftFrames) - baseFrame
            if keep > 0 {
                buffer.removeFirst(keep * Self.hop)
                baseFrame += keep
            }
        }
        return frames
    }

    /// One frame: ML if it is confident, otherwise the autocorrelation fallback for high whistling.
    private func hybridFrame(index: Int, pitch: [Double], confidence: [Float]) -> PitchFrame {
        let timeOffset = Double(baseFrame + index) * Double(Self.hop) / Self.sampleRate
        let hopStart = index * Self.hop
        let hopEnd = min(hopStart + Self.hop, buffer.count)
        var peak: Float = 0
        var sumSquares: Double = 0
        if hopStart < hopEnd {
            for sample in buffer[hopStart..<hopEnd] {
                peak = max(peak, abs(sample))
                sumSquares += Double(sample) * Double(sample)
            }
        }
        let rms = hopEnd > hopStart
            ? (sumSquares / Double(hopEnd - hopStart)).squareRoot() : 0

        var mlConfidence = index < confidence.count ? Double(confidence[index]) : 0
        if peak < Self.silencePeak { mlConfidence = 0 }
        let mlPitch = index < pitch.count ? pitch[index] : 0
        let mlVoiced = mlConfidence >= 0.5 && mlPitch > 0

        // Whistle fallback: only when there is energy in the frame itself, and only for high
        // pitches the model does not cover. Computed only when the ML is not confident or
        // when it reports a high pitch that might be an octave below the whistle.
        if peak >= Self.fallbackPeakGate, !mlVoiced || mlPitch > 1_000 {
            let frameEnd = (index + 1) * Self.hop
            let windowStart = max(0, frameEnd - 2048)
            if frameEnd - windowStart >= 512, frameEnd <= buffer.count {
                let window = Array(buffer[windowStart..<frameEnd])
                if let auto = PitchDetector.analyze(samples: window,
                                                    sampleRate: Self.sampleRate),
                   auto.frequency > 1_900, auto.clarity >= 0.90,
                   !mlVoiced || auto.frequency > mlPitch * 1.8 {
                    // Stored RMS is the hop RMS (not the window RMS), so
                    // the onset evidence stays local to this frame.
                    return PitchFrame(
                        timeOffset: timeOffset, result: auto,
                        engine: .autocorrelation,
                        stored: StoredPitchFrame(
                            time: timeOffset, frequency: auto.frequency,
                            confidence: auto.clarity, rms: rms, rmsMin: rms,
                            dt: Double(Self.hop) / Self.sampleRate,
                            engine: .autocorrelation))
                }
            }
        }

        let stored = StoredPitchFrame(
            time: timeOffset, frequency: mlPitch, confidence: mlConfidence,
            rms: rms, rmsMin: rms,
            dt: Double(Self.hop) / Self.sampleRate, engine: .ml)
        if mlVoiced {
            return PitchFrame(
                timeOffset: timeOffset,
                result: PitchResult(frequency: mlPitch,
                                    clarity: min(1, mlConfidence), rms: rms),
                engine: .ml, stored: stored)
        }
        return PitchFrame(timeOffset: timeOffset, result: nil,
                          engine: .ml, stored: stored)
    }

    /// Full-fallback frame (the model failed): autocorrelation only.
    private func autocorrelationFrame(index: Int) -> PitchFrame {
        let timeOffset = Double(baseFrame + index) * Double(Self.hop) / Self.sampleRate
        let hopRMS = self.hopRMS(index: index)
        let frameEnd = (index + 1) * Self.hop
        let windowStart = max(0, frameEnd - 2048)
        guard frameEnd - windowStart >= 512, frameEnd <= buffer.count else {
            return PitchFrame(
                timeOffset: timeOffset, result: nil, engine: .autocorrelation,
                stored: StoredPitchFrame(
                    time: timeOffset, frequency: 0, confidence: 0,
                    rms: hopRMS, rmsMin: hopRMS,
                    dt: Double(Self.hop) / Self.sampleRate,
                    engine: .autocorrelation))
        }
        let window = Array(buffer[windowStart..<frameEnd])
        let result = PitchDetector.analyze(samples: window, sampleRate: Self.sampleRate)
        // Stored RMS is the local hop RMS, as in the hybrid whistle path.
        return PitchFrame(
            timeOffset: timeOffset, result: result, engine: .autocorrelation,
            stored: StoredPitchFrame(
                time: timeOffset, frequency: result?.frequency ?? 0,
                confidence: result?.clarity ?? 0,
                rms: hopRMS, rmsMin: hopRMS,
                dt: Double(Self.hop) / Self.sampleRate,
                engine: .autocorrelation))
    }

    /// RMS of one 16 ms hop inside the current buffer.
    private func hopRMS(index: Int) -> Double {
        let hopStart = index * Self.hop
        let hopEnd = min(hopStart + Self.hop, buffer.count)
        guard hopStart < hopEnd else { return 0 }
        var sumSquares: Double = 0
        for sample in buffer[hopStart..<hopEnd] {
            sumSquares += Double(sample) * Double(sample)
        }
        return (sumSquares / Double(hopEnd - hopStart)).squareRoot()
    }

    // MARK: - Running the model

    private func runModel(audio: [Float]) throws -> (pitch: [Double], confidence: [Float]) {
        let result = model.infer(audio: audio, fmin: Self.fmin, fmax: Self.fmax)
        guard result.pitch.count == result.confidence.count,
              !result.pitch.isEmpty else {
            throw MLPitchError.unexpectedOutput
        }
        return result
    }
}
