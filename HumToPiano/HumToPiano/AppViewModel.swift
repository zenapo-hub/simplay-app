import AVFoundation
import Foundation
import SwiftUI

/// Files ready to share (for example, a MIDI file, or a debug
/// recording plus its diagnostics) via the iOS share sheet.
struct ExportFile: Identifiable {
    let id = UUID()
    let urls: [URL]
}

/// The heart of the app: microphone recording, splitting pitches into
/// a melody, piano playback, local saving, and export.
@MainActor
final class AppViewModel: ObservableObject {
    // MARK: State shown on screen

    @Published var isRecording = false
    @Published var isPlaying = false
    @Published var playingIndex: Int?
    @Published var liveMidi: Int?
    @Published var liveFrequency: Double = 0
    @Published var liveCents: Int = 0
    @Published var liveClarity: Double = 0
    @Published var notes: [MelodyNote] = [] {
        didSet {
            // The melody changed — the playing arrangement no longer matches it.
            if isPlayingArrangement { stopArrangement() }
        }
    }
    @Published var tempo: Double = 100
    @Published var melodyName: String = ""
    @Published var savedMelodies: [SavedMelody] = []
    @Published var addKeyboardNotes = true
    @Published var errorMessage: String?
    @Published var statusMessage: String?
    @Published var exportFile: ExportFile?

    // MARK: Pop band arrangement state

    @Published var isPlayingArrangement = false
    @Published var isPreparingArrangement = false
    @Published var currentBar: Int?
    @Published var arrangementVariant = 0
    @Published var energy: ArrangementEnergy = .normal {
        didSet { if isPlayingArrangement { stopArrangement() } }
    }
    @Published var includeDrums = true {
        didSet { if isPlayingArrangement { stopArrangement() } }
    }
    @Published var includeBass = true {
        didSet { if isPlayingArrangement { stopArrangement() } }
    }
    @Published var includeGuitar = true {
        didSet { if isPlayingArrangement { stopArrangement() } }
    }
    @Published var includeMelodyPiano = true {
        didSet { if isPlayingArrangement { stopArrangement() } }
    }
    /// Musical off-key correction (HMM): Off / Gentle / Strong.
    /// Applies to melody playback, the arrangement, and MIDI export.
    /// The original melody does not change.
    @Published var correctionStrength: CorrectionStrength = .gentle {
        didSet {
            if isPlayingArrangement { stopArrangement() }
            if isPlaying { stopPlayback() }
        }
    }
    /// Notes whose correction the user manually undid.
    @Published var excludedCorrectionIDs: Set<UUID> = [] {
        didSet { if isPlayingArrangement { stopArrangement() } }
    }

    // MARK: Smart detection (ML) state

    /// Smart detection with the on-device SwiftF0 model. Off = version 2 behavior.
    @Published var useMLDetection = true
    /// The engine that detected the most recent note (for display).
    @Published var activeEngine: PitchEngineKind?
    /// Small diagnostics line from the last recording (v4.9.2):
    /// input sample rate, peak level, average ML confidence, frame
    /// and note counts — so a screenshot is decisive if recognition
    /// misbehaves on device.
    @Published var diagnosticsLine: String?
    /// True when the last hum recording is held in memory for the
    /// optional debug share (v4.9.3). Memory only; a new recording
    /// replaces it and nothing is sent anywhere without an explicit tap.
    @Published var hasDebugRecording = false
    /// Live raw input level for the meter (v5.0.0): smoothed RMS
    /// before any gain normalization, so the meter shows how
    /// quiet the singing really is at the microphone.
    @Published var liveInputLevel: Double = 0
    /// Raw peak RMS so far in this recording (v5.0.0).
    @Published var inputPeakRMS: Double = 0
    /// True while recording when the raw peak is still below
    /// ~0.08 RMS after a grace period, or ML confidence stays
    /// low despite audible input (v5.0.0).
    @Published var tooQuietWarning = false

    // MARK: Target key state (transposition)

    /// The key the user chose to move the melody to. nil = the original
    /// key. The original melody (`notes`) does not change — the shift is
    /// a layer above it, like off-key correction, and one tap returns to the original.
    @Published var targetKey: MusicalKey? {
        didSet {
            if isPlayingArrangement { stopArrangement() }
            if isPlaying { stopPlayback() }
        }
    }

    /// The key detected from the original melody.
    var detectedKey: MusicalKey {
        let key = ArrangementEngine.detectKey(notes: notes)
        return MusicalKey(tonic: key.tonic, isMinor: key.isMinor)
    }

    /// The key the melody is currently in, for display and playback.
    var effectiveKey: MusicalKey { targetKey ?? detectedKey }

    /// How many semitones the melody is currently shifted by (0 in the original key).
    var keyShift: Int {
        guard let targetKey else { return 0 }
        return KeyTransposer.shift(from: detectedKey, to: targetKey, notes: notes)
    }

    /// The notes as displayed and played: the original, shifted to the
    /// target key if one is chosen. Off-key correction, the band, saving,
    /// and export all work on these, so everything matches the chosen key.
    var effectiveNotes: [MelodyNote] {
        KeyTransposer.transposed(notes: notes, by: keyShift)
    }

    /// The current off-key correction result, cached.
    var correction: CorrectionResult { computeCorrection().result }

    private var correctionCache: (notes: [MelodyNote],
                                  strength: CorrectionStrength,
                                  excluded: Set<UUID>,
                                  result: CorrectionResult,
                                  tonic: Int, isMinor: Bool)?

    private func computeCorrection()
        -> (result: CorrectionResult, tonic: Int, isMinor: Bool) {
        let base = effectiveNotes
        let key = effectiveKey
        if let cache = correctionCache,
           cache.notes == base,
           cache.strength == correctionStrength,
           cache.excluded == excludedCorrectionIDs,
           cache.tonic == key.tonic,
           cache.isMinor == key.isMinor {
            return (cache.result, cache.tonic, cache.isMinor)
        }
        let result = MelodyCorrection.correct(notes: base,
                                              tonic: key.tonic,
                                              isMinor: key.isMinor,
                                              strength: correctionStrength,
                                              excludedIDs: excludedCorrectionIDs)
        correctionCache = (base, correctionStrength, excludedCorrectionIDs,
                           result, key.tonic, key.isMinor)
        return (result, key.tonic, key.isMinor)
    }

    /// The current arrangement, recomputed from the corrected melody, tempo, and settings.
    var arrangement: Arrangement? {
        let computed = computeCorrection()
        return ArrangementEngine.makeArrangement(
            notes: computed.result.notes, tempo: tempo,
            variant: arrangementVariant,
            energy: energy,
            keyOverride: (computed.tonic, computed.isMinor),
            correctedCount: computed.result.correctedCount)
    }

    // MARK: Audio

    private let synth = PianoSynth()
    private let bandPlayer = BandPlayer()
    private let recordingEngine = AVAudioEngine()
    private var mlEngine: MLPitchEngine?
    private var mlPipelineActive = false
    private var recordingGeneration = 0
    private var acceptingFrames = false
    private var recordingStartTime: TimeInterval = 0
    private var candidateThreshold = 3
    private var medianLength = 7
    private var hangoverFrames = 3
    /// Every frame of the current recording, for the global
    /// re-segmentation when recording stops (v4.8). Memory only,
    /// cleared after each recording; capped at 120 seconds.
    private var storedFrames: [StoredPitchFrame] = []
    /// Notes that existed before this recording started; the DP result
    /// replaces only the notes this recording added.
    private var recordingBaseNoteCount = 0
    private var mlFailureNote = false
    /// Exact 16kHz mono samples fed to the model, for debug share.
    private let debugCapture = DebugCapture()
    private var debugInputSampleRate: Double = 0
    private var debugInputChannels: Int = 0
    /// Raw (pre-gain) peak RMS; the diagnostics peak stays raw so
    /// a quiet take is visible as quiet (v5.0.0).
    private var debugPeakRMS: Double = 0
    /// Peak RMS of the samples the model actually heard (after
    /// gain normalization, v5.0.0).
    private var debugModelPeakRMS: Double = 0
    private var debugInputGain: Double = 1
    private var debugTooQuiet = false
    /// Centralized input gain normalization before the ML model
    /// (v5.0.0). The debug capture holds the gained samples —
    /// exactly what the model heard.
    private let inputGain = InputGainNormalizer()
    private var lastLevelUpdateTime: Double = -1
    private var confidenceAttemptFrames = 0
    private var confidenceAttemptSum: Double = 0
    private var debugAvgConfidence: Double = 0
    private var debugFrameCount: Int = 0
    private var debugSegmentedCount: Int = 0
    private var debugUseML = true
    private var debugCorrection: CorrectionStrength = .gentle
    private var debugResultNotes: [MelodyNote] = []
    private var debugTempURLs: [URL] = []
    private let frameInbox = FrameInbox()
    private var playbackTask: Task<Void, Never>?
    private var arrangementTask: Task<Void, Never>?

    // MARK: Note segmentation state

    private struct ActiveNote {
        var midi: Int
        var start: TimeInterval
        var peakRMS: Double
        var gapStart: TimeInterval?
        var dipStart: TimeInterval?
        var lastTime: TimeInterval
        var centsWeightedSum: Double = 0
        var weightSum: Double = 0
        var confidenceSum: Double = 0
        var sampleCount: Int = 0
    }

    private struct Candidate {
        var midi: Int
        var firstSeen: TimeInterval
        var frames: Int
        var centsWeightedSum: Double = 0
        var weightSum: Double = 0
        var confidenceSum: Double = 0
        var sampleCount: Int = 0
    }

    private var activeNote: ActiveNote?
    private var candidate: Candidate?
    private var recentMidiFloats: [Double] = []
    /// The live semitone after 65-cent hysteresis (v4.8).
    private var quantizedMidi: Int?
    private var unvoicedRun = 0
    private var firstUnvoicedTime: TimeInterval = 0

    private let savedKey = "savedMelodies.v1"

    init() {
        loadSavedMelodies()
    }

    // MARK: - Recording

    func toggleRecording() {
        if isRecording {
            stopRecording()
        } else {
            startRecording()
        }
    }

    private func startRecording() {
        stopPlayback()
        // A new recording is added to the original melody, so return to
        // the original key so the new notes match what is being sung.
        targetKey = nil
        errorMessage = nil
        statusMessage = nil

        AVAudioApplication.requestRecordPermission { [weak self] granted in
            // A fixed copy of the weak reference: Swift 6 forbids
            // referring to the weak self from inside a nested closure.
            let viewModel = self
            Task { @MainActor in
                guard let viewModel else { return }
                if granted {
                    viewModel.beginCapturing()
                } else {
                    viewModel.errorMessage = "No microphone access. You can allow access in iPhone Settings: Privacy & Security → Microphone → Simplay, then try again."
                }
            }
        }
    }

    private func beginCapturing() {
        do {
            let session = AVAudioSession.sharedInstance()
            // Recording category without Bluetooth A2DP (v4.9.2): A2DP
            // is output-only, but keeping the recording route plain
            // avoids route/format surprises. Pin the preferred rate
            // so the hardware format the converter is built from is
            // the format that actually arrives.
            try session.setCategory(.playAndRecord, mode: .default,
                                    options: [.defaultToSpeaker])
            try? session.setPreferredSampleRate(48_000)
            try? session.setPreferredInputNumberOfChannels(1)
            try session.setActive(true)
        } catch {
            errorMessage = "Couldn't start the audio system. Try closing other apps that use the microphone and try again."
            return
        }

        let input = recordingEngine.inputNode
        // Prepare before reading the format and building the
        // converter, so both use the final hardware format.
        recordingEngine.prepare()
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            errorMessage = "No available microphone found. If you are running in the simulator, try a real iPhone."
            return
        }
        diagnosticsLine = "Input: \(Int(format.sampleRate)) Hz, \(format.channelCount) ch"
        debugCapture.reset()
        inputGain.reset()
        liveInputLevel = 0
        inputPeakRMS = 0
        tooQuietWarning = false
        lastLevelUpdateTime = -1
        confidenceAttemptFrames = 0
        confidenceAttemptSum = 0
        debugInputGain = 1
        debugTooQuiet = false
        debugModelPeakRMS = 0
        hasDebugRecording = false
        debugInputSampleRate = format.sampleRate
        debugInputChannels = Int(format.channelCount)
        debugUseML = useMLDetection
        debugCorrection = correctionStrength
        debugResultNotes = []
        for url in debugTempURLs {
            try? FileManager.default.removeItem(at: url)
        }
        debugTempURLs = []

        activeNote = nil
        candidate = nil
        recentMidiFloats = []
        quantizedMidi = nil
        unvoicedRun = 0
        storedFrames = []
        recordingBaseNoteCount = notes.count
        clearLiveNote()
        mlFailureNote = false
        recordingGeneration += 1
        let generation = recordingGeneration
        acceptingFrames = true

        // Prepare the ML engine and the 16kHz converter. If anything
        // fails, fall back to the regular version 2 detection — recording does not break.
        mlPipelineActive = false
        // The 16kHz converter is built even when ML is off, only so the
        // optional debug recording holds exactly the samples the model
        // would have received. Detection itself is unchanged.
        var converter: AVAudioConverter?
        if let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: MLPitchEngine.sampleRate,
            channels: 1, interleaved: false) {
            converter = AVAudioConverter(from: format, to: targetFormat)
        }
        if useMLDetection {
            do {
                if mlEngine == nil {
                    mlEngine = try MLPitchEngine()
                }
                mlEngine?.reset()
                guard converter != nil else {
                    throw MLPitchEngine.MLPitchError.modelNotFound
                }
                mlPipelineActive = true
            } catch {
                mlPipelineActive = false
                mlFailureNote = true
            }
        }
        // Live-path parameters (v4.8): median-7 + hangover 3 on the
        // 16 ms ML pipeline, median-3 + hangover 1 on 42.7 ms chunks.
        let frameInterval = mlPipelineActive ? 0.016 : 2048.0 / format.sampleRate
        medianLength = max(3, min(9, Int((0.112 / frameInterval).rounded()) | 1))
        hangoverFrames = max(1, Int((0.048 / frameInterval).rounded()))
        candidateThreshold = mlPipelineActive ? 3 : 2
        activeEngine = mlPipelineActive ? .ml : .autocorrelation

        input.removeTap(onBus: 0)
        if mlPipelineActive, let converter, let engine = mlEngine {
            let inbox = frameInbox
            let capture = debugCapture
            let gainNormalizer = inputGain
            let converterBox = ConverterBox(converter)
            let inputSampleRate = format.sampleRate
            // The callback is defined outside the tap so the tap itself
            // never captures self: the viewModel holds the audio engine,
            // which holds the tap, and a strong capture would create a
            // cycle. Inside the callback, make a fixed copy of the weak
            // reference before the nested Task (a Swift 6 requirement).
            let onFrames: @Sendable ([PitchFrame], Bool) -> Void =
                { [weak self] frames, failedNow in
                    inbox.append(frames, failedNow: failedNow)
                    let viewModel = self
                    Task { @MainActor in
                        viewModel?.drainMLFrames(generation: generation)
                    }
                }
            input.installTap(onBus: 0, bufferSize: 2048, format: format) { buffer, _ in
                guard let samples = Self.convertTo16k(buffer: buffer,
                                                      converter: converterBox.converter,
                                                      inputSampleRate: inputSampleRate)
                else { return }
                // Gain normalization is centralized here, before
                // both the debug capture and the model, so the
                // debug WAV is exactly what the model heard.
                let gained = gainNormalizer.process(samples)
                capture.append(gained)
                engine.push(samples: gained, onFrames: onFrames)
            }
        } else {
            let sampleRate = format.sampleRate
            let capture = debugCapture
            let gainNormalizer = inputGain
            let converterBox = converter.map { ConverterBox($0) }
            input.installTap(onBus: 0, bufferSize: 2048, format: format) { [weak self] buffer, _ in
                if let converterBox,
                   let debugSamples = AppViewModel.convertTo16k(
                       buffer: buffer, converter: converterBox.converter,
                       inputSampleRate: sampleRate) {
                    // ML is off: no gain (detection is unchanged),
                    // but track the raw level for the meter.
                    gainNormalizer.observe(debugSamples)
                    capture.append(debugSamples)
                }
                guard let channel = buffer.floatChannelData?[0] else { return }
                let frameCount = Int(buffer.frameLength)
                guard frameCount > 0 else { return }
                let samples = Array(UnsafeBufferPointer(start: channel, count: frameCount))
                let result = PitchDetector.analyze(samples: samples, sampleRate: sampleRate)
                // Chunk level and the quietest ~10.7 ms sub-window, so a
                // short dip between repeated notes stays visible to the
                // global segmentation even inside a 42.7 ms chunk.
                var chunkSquares: Double = 0
                for sample in samples { chunkSquares += Double(sample) * Double(sample) }
                let chunkRMS = (chunkSquares / Double(frameCount)).squareRoot()
                let subLength = max(1, frameCount / 4)
                var rmsMin = chunkRMS
                var subStart = 0
                while subStart + subLength <= frameCount {
                    var subSquares: Double = 0
                    for sample in samples[subStart..<(subStart + subLength)] {
                        subSquares += Double(sample) * Double(sample)
                    }
                    rmsMin = min(rmsMin,
                                 (subSquares / Double(subLength)).squareRoot())
                    subStart += subLength
                }
                let chunkInterval = Double(frameCount) / sampleRate
                let now = ProcessInfo.processInfo.systemUptime
                // A fixed copy of the weak reference before the nested Task.
                let viewModel = self
                Task { @MainActor in
                    guard let viewModel, viewModel.acceptingFrames,
                          viewModel.recordingGeneration == generation else { return }
                    let stored = StoredPitchFrame(
                        time: now - viewModel.recordingStartTime,
                        frequency: result?.frequency ?? 0,
                        confidence: result?.clarity ?? 0,
                        rms: result?.rms ?? chunkRMS,
                        rmsMin: rmsMin,
                        dt: chunkInterval,
                        engine: .autocorrelation)
                    viewModel.process(result: result, at: now, stored: stored)
                }
            }
        }

        do {
            recordingStartTime = ProcessInfo.processInfo.systemUptime
            try recordingEngine.start()
            isRecording = true
            if mlPipelineActive {
                statusMessage = "Recording with smart detection (ML)… Hum, whistle, or sing \"la la la\". A short pause between notes helps separate them."
            } else if mlFailureNote {
                statusMessage = "Smart detection (ML) is not available right now; recording with regular detection. Hum, whistle, or sing \"la la la\"."
            } else {
                statusMessage = "Recording… Hum, whistle, or sing \"la la la\". A short pause between notes helps separate them."
            }
        } catch {
            input.removeTap(onBus: 0)
            acceptingFrames = false
            errorMessage = "Couldn't start recording. Check that no other app is using the microphone and try again."
        }
    }

    /// Converts a chunk of microphone audio to 16kHz mono, as the model
    /// expects. Called from the audio thread; the converter is used only there.
    private nonisolated static func convertTo16k(buffer: AVAudioPCMBuffer,
                                                 converter: AVAudioConverter,
                                                 inputSampleRate: Double) -> [Float]? {
        let ratio = MLPitchEngine.sampleRate / inputSampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 1024
        guard let output = AVAudioPCMBuffer(pcmFormat: converter.outputFormat,
                                            frameCapacity: capacity) else {
            return nil
        }
        // State inside a box, so the closure does not capture and mutate
        // a local var (forbidden in a concurrent closure in Swift 6).
        final class SuppliedBox { var supplied = false }
        let suppliedBox = SuppliedBox()
        var conversionError: NSError?
        let status = converter.convert(to: output, error: &conversionError) { _, outStatus in
            if suppliedBox.supplied {
                outStatus.pointee = .noDataNow
                return nil
            }
            suppliedBox.supplied = true
            outStatus.pointee = .haveData
            return buffer
        }
        guard status != .error, conversionError == nil,
              let channel = output.floatChannelData?[0],
              output.frameLength > 0 else {
            return nil
        }
        return Array(UnsafeBufferPointer(start: channel,
                                         count: Int(output.frameLength)))
    }

    /// Processes ML frames arriving from the engine, in order.
    private func drainMLFrames(generation: Int) {
        guard acceptingFrames, recordingGeneration == generation else { return }
        let (frames, failedNow) = frameInbox.drain()
        if failedNow {
            mlFailureNote = true
            statusMessage = "Smart detection (ML) failed partway through; continuing with regular detection — the recording was not harmed."
        }
        for frame in frames {
            processFrame(frame)
        }
    }

    private func processFrame(_ frame: PitchFrame) {
        activeEngine = frame.engine
        process(result: frame.result, at: recordingStartTime + frame.timeOffset,
                stored: frame.stored)
    }

    func stopRecording() {
        guard isRecording else { return }
        recordingEngine.inputNode.removeTap(onBus: 0)
        recordingEngine.stop()
        isRecording = false

        if mlPipelineActive, let engine = mlEngine {
            // First drain frames that already arrived, then the rest of
            // the stream (including the lookahead), and only then close the last note.
            let flushed = engine.flushSync()
            let (pending, pendingFailed) = frameInbox.drain()
            if pendingFailed || flushed.failedNow {
                mlFailureNote = true
            }
            for frame in pending { processFrame(frame) }
            for frame in flushed.frames { processFrame(frame) }
            mlPipelineActive = false
        }
        acceptingFrames = false
        recordingGeneration += 1
        finishRecording()
    }

    private func finishRecording() {
        let now = ProcessInfo.processInfo.systemUptime
        if let active = activeNote {
            finalize(active, endingAt: active.gapStart ?? now)
        }
        activeNote = nil
        candidate = nil
        quantizedMidi = nil
        unvoicedRun = 0
        clearLiveNote()

        // Global re-segmentation of the whole recording (v4.8). The live
        // result above is only the display; this replaces the notes this
        // recording added. If the DP finds nothing but the live path did,
        // the live result stays — a recording is never lost.
        let segmented = HumRefiner.refine(
            notes: HumSegmenter.segment(frames: storedFrames),
            frames: storedFrames,
            samples: debugCapture.snapshot())
        // Diagnostics (v4.9.2): what the pipeline actually saw.
        // v5.0.0: the peak shown is the RAW peak (before gain), so
        // a quiet take reads as quiet; the applied gain and the
        // model-side peak go to the debug JSON.
        let modelPeakRMS = storedFrames.map(\.rms).max() ?? 0
        let gainSnapshot = inputGain.snapshot()
        let peakRMS = max(inputPeakRMS, gainSnapshot.rawPeakRMS)
        let lowConfidence = confidenceAttemptFrames >= 40
            && confidenceAttemptSum / Double(confidenceAttemptFrames) < 0.35
        let tooQuiet = peakRMS < 0.08 || lowConfidence
        let voicedFrames = storedFrames.filter { $0.confidence >= 0.5 }
        let avgConfidence = voicedFrames.isEmpty ? 0
            : voicedFrames.reduce(0.0) { $0 + $1.confidence }
                / Double(voicedFrames.count)
        let inputDescription = diagnosticsLine ?? "Input: ?"
        diagnosticsLine = "\(inputDescription) · peak \(String(format: "%.3f", peakRMS))"
            + (gainSnapshot.gain > 1.01
                ? " · gain x\(String(format: "%.1f", gainSnapshot.gain))" : "")
            + " · ML conf \(String(format: "%.2f", avgConfidence))"
            + " · \(storedFrames.count) frames → \(segmented.count) notes"
        debugPeakRMS = peakRMS
        debugModelPeakRMS = modelPeakRMS
        debugInputGain = gainSnapshot.gain
        debugTooQuiet = tooQuiet
        debugAvgConfidence = avgConfidence
        debugFrameCount = storedFrames.count
        debugSegmentedCount = segmented.count
        hasDebugRecording = debugCapture.sampleCount > 0
        storedFrames = []
        if !segmented.isEmpty {
            // v4.9.6: exact sung timing in seconds, no beat
            // quantization (which drifted onsets up to 0.3 s).
            // Beats are still stored (seconds at 100 bpm) for the
            // arrangement/MIDI, which quantize on their own grids.
            // Velocity follows the sung level. v5.0.0 removed the
            // extra re-attack accent on repeated notes (soft
            // articulation: repeats separate by a short gap).
            let peakMax = max(segmented.map(\.peakLevel).max() ?? 0, 1e-9)
            let dpNotes = segmented.enumerated().map { index, note in
                let nextStart = index + 1 < segmented.count
                    ? segmented[index + 1].start : note.end
                let durationSeconds = max(0.07, note.end - note.start)
                let restSeconds = min(max(nextStart - note.end, 0), 0.75)
                let velocity = 0.75 + 0.45 * (note.peakLevel / peakMax)
                return MelodyNote(
                    midi: note.midi,
                    durationBeats: durationSeconds / 0.6,
                    centsDeviation: note.centsDeviation,
                    confidence: note.confidence,
                    restBeatsAfter: restSeconds / 0.6,
                    durationSeconds: durationSeconds,
                    restSecondsAfter: restSeconds,
                    velocity: min(velocity, 1.25),
                    fromStepwiseOrGap: note.isStepwiseOrGap ? true : nil,
                    plateauCenter: note.center,
                    isScoop: note.isScoop ? true : nil,
                    isSplitNote: note.isSplitNote ? true : nil,
                    finalRepeatCandidateOffset:
                        index == segmented.count - 1
                        ? note.finalRepeatCandidateOffset : nil)
            }
            notes = Array(notes.prefix(recordingBaseNoteCount)) + dpNotes
            if notes.count > 200 {
                notes.removeFirst(notes.count - 200)
            }
            debugResultNotes = dpNotes
        } else {
            debugResultNotes = Array(notes.dropFirst(recordingBaseNoteCount))
        }

        let failureSuffix = mlFailureNote
            ? " Smart detection (ML) did not work this time, so the recording used regular detection."
            : ""
        let addedNotes = max(0, notes.count - recordingBaseNoteCount)
        tooQuietWarning = false
        liveInputLevel = 0
        if addedNotes <= 1, tooQuiet {
            // v5.0.0: a near-empty result from a quiet take is a
            // level problem first — say so and prompt a re-record
            // instead of presenting it as a melody.
            statusMessage = "Too quiet — move phone closer and try recording again. Hum a little louder, close to the iPhone, and hold each note for a moment." + failureSuffix
        } else if notes.isEmpty {
            statusMessage = "No notes were detected. Try moving closer to the iPhone, humming louder and more clearly, and holding each note for a moment." + failureSuffix
        } else {
            statusMessage = "Recorded \(notes.count) notes. Tap Play to hear the melody on the piano." + failureSuffix
        }
    }

    // MARK: Splitting the pitch stream into a melody

    /// Live segmentation (display only; the final result comes from the
    /// global DP in `finishRecording`). v4.8: longer median smoothing,
    /// 65-cent semitone hysteresis against vibrato, a short voiced
    /// hangover bridging consonant dropouts, and repeat splitting on a
    /// fast volume dip or gap against a decaying peak.
    private func process(result: PitchResult?, at now: TimeInterval,
                         stored: StoredPitchFrame) {
        guard acceptingFrames else { return }
        if storedFrames.count < 7500, stored.time <= 120 {
            storedFrames.append(stored)
        }
        // Level meter (v5.0.0) updates from the stored frame
        // BEFORE the voiced guard below, so silence and quiet
        // singing still move the meter and can raise the warning.
        if stored.rms > 0.02 {
            confidenceAttemptFrames += 1
            confidenceAttemptSum += stored.confidence
        }
        updateLevelMeter(stored: stored)

        guard let result else {
            if unvoicedRun == 0 { firstUnvoicedTime = now }
            unvoicedRun += 1
            // Hangover: ignore a few unvoiced frames completely, so a
            // "la" consonant or a momentary confidence dip does not
            // reset the candidate or cut the note.
            if unvoicedRun <= hangoverFrames { return }
            clearLiveNote()
            recentMidiFloats = []
            candidate = nil
            quantizedMidi = nil
            if var active = activeNote {
                if active.gapStart == nil {
                    active.gapStart = firstUnvoicedTime
                    activeNote = active
                } else if let gapStart = active.gapStart, now - gapStart > 0.22 {
                    // Silence long enough — the note has ended.
                    finalize(active, endingAt: gapStart)
                    activeNote = nil
                }
            }
            return
        }
        unvoicedRun = 0

        // Smoothing: the median of recent measurements (7 frames on the
        // ML pipeline, 3 on autocorrelation chunks) prevents jumps.
        let midiFloat = NoteNames.midiFloat(frequency: result.frequency)
        recentMidiFloats.append(midiFloat)
        if recentMidiFloats.count > medianLength { recentMidiFloats.removeFirst() }
        let sorted = recentMidiFloats.sorted()
        let median = sorted[sorted.count / 2]
        // Hysteresis: the semitone changes only after crossing 65 cents
        // from its center, so vibrato around a boundary does not flip it.
        if quantizedMidi == nil
            || abs(median - Double(quantizedMidi ?? 0)) * 100 > 65 {
            quantizedMidi = Int(median.rounded())
        }
        let midi = quantizedMidi ?? Int(median.rounded())
        let cents = Int(((median - Double(midi)) * 100).rounded())

        liveMidi = midi
        liveFrequency = result.frequency
        liveCents = max(-50, min(50, cents))
        liveClarity = result.clarity

        // Up to MIDI 108, so high whistling (97-100) is accepted.
        guard midi >= 36, midi <= 108 else { return }

        // Deviation/confidence sample for the saved note, for off-key correction.
        let sampleCents = max(-50.0, min(50.0, (median - Double(midi)) * 100))
        let sampleWeight = max(result.clarity, 0.05)

        if var active = activeNote, active.midi == midi {
            // Decaying peak (0.5 s time constant), so a note that starts
            // loud and fades does not block repeat detection forever.
            let frameGap = now - active.lastTime
            active.peakRMS = max(result.rms,
                                 active.peakRMS * exp(-frameGap / 0.5))
            active.lastTime = now
            let age = now - active.start

            // Fast dip + recovery = a legato repeat ("la-la" with no
            // silence). A slow swell dip lasts longer than 0.14 s and
            // does not split.
            if active.dipStart == nil {
                if result.rms < 0.55 * active.peakRMS, age > 0.12 {
                    active.dipStart = now
                }
            } else if let dipStart = active.dipStart,
                      result.rms > 0.80 * active.peakRMS {
                if now - dipStart <= 0.14, age > 0.18 {
                    finalize(active, endingAt: dipStart)
                    activeNote = ActiveNote(
                        midi: midi, start: now, peakRMS: result.rms,
                        gapStart: nil, dipStart: nil, lastTime: now,
                        centsWeightedSum: sampleCents * sampleWeight,
                        weightSum: sampleWeight,
                        confidenceSum: result.clarity, sampleCount: 1)
                    candidate = nil
                    return
                }
                active.dipStart = nil
            }

            // The same note continues — unless there was a short gap in
            // the middle, in which case it is a new note at the same pitch.
            if let gapStart = active.gapStart {
                let gap = now - gapStart
                let recovered = result.rms > 0.45 * active.peakRMS
                if recovered && gap >= 0.05 {
                    finalize(active, endingAt: gapStart)
                    activeNote = ActiveNote(
                        midi: midi, start: now, peakRMS: result.rms,
                        gapStart: nil, dipStart: nil, lastTime: now,
                        centsWeightedSum: sampleCents * sampleWeight,
                        weightSum: sampleWeight,
                        confidenceSum: result.clarity, sampleCount: 1)
                    candidate = nil
                    return
                } else if recovered {
                    active.gapStart = nil
                }
            }
            active.centsWeightedSum += sampleCents * sampleWeight
            active.weightSum += sampleWeight
            active.confidenceSum += result.clarity
            active.sampleCount += 1
            // A sharp drop in volume marks the start of a gap between repeated notes.
            if active.gapStart == nil,
               result.rms < 0.40 * active.peakRMS,
               age > 0.12 {
                active.gapStart = now
            }
            activeNote = active
            candidate = nil
            return
        }

        // A new (or first) note: wait for confirmation from several
        // consecutive measurements before switching, so momentary noise
        // does not create a wrong note.
        if var current = candidate, current.midi == midi {
            current.frames += 1
            current.centsWeightedSum += sampleCents * sampleWeight
            current.weightSum += sampleWeight
            current.confidenceSum += result.clarity
            current.sampleCount += 1
            candidate = current
        } else {
            candidate = Candidate(midi: midi, firstSeen: now, frames: 1,
                                  centsWeightedSum: sampleCents * sampleWeight,
                                  weightSum: sampleWeight,
                                  confidenceSum: result.clarity,
                                  sampleCount: 1)
        }

        if let current = candidate, current.frames >= candidateThreshold {
            if let active = activeNote {
                finalize(active, endingAt: current.firstSeen)
            }
            activeNote = ActiveNote(midi: midi, start: current.firstSeen,
                                    peakRMS: result.rms, gapStart: nil,
                                    dipStart: nil, lastTime: now,
                                    centsWeightedSum: current.centsWeightedSum,
                                    weightSum: current.weightSum,
                                    confidenceSum: current.confidenceSum,
                                    sampleCount: current.sampleCount)
            candidate = nil
        }
    }

    /// Live level meter + too-quiet warning (v5.0.0), throttled
    /// to about every 80 ms of audio. The meter and the peak are
    /// RAW (pre-gain): gain normalization helps the model, but
    /// the user should still see when the phone is too far away.
    /// `stored.rms` is the model-side (gained) hop RMS, so the
    /// raw hop level is recovered by dividing out the gain; the
    /// normalizer's chunk level keeps the meter responsive.
    private func updateLevelMeter(stored: StoredPitchFrame) {
        guard isRecording else { return }
        if lastLevelUpdateTime >= 0,
           stored.time - lastLevelUpdateTime < 0.08 { return }
        lastLevelUpdateTime = stored.time
        let snapshot = inputGain.snapshot()
        let rawHopRMS = stored.rms / max(snapshot.gain, 1.0)
        inputPeakRMS = max(inputPeakRMS, snapshot.rawPeakRMS, rawHopRMS)
        let rawLevel = max(snapshot.latestRawRMS, rawHopRMS)
        liveInputLevel = max(rawLevel, liveInputLevel * 0.55)
        let lowConfidence = confidenceAttemptFrames >= 40
            && confidenceAttemptSum / Double(confidenceAttemptFrames) < 0.35
        // Two seconds of grace so the warning does not flash
        // before the user starts humming.
        tooQuietWarning = stored.time >= 2.0
            && (inputPeakRMS < 0.08 || lowConfidence)
    }

    /// Note length in beats, rounded to an eighth beat (v4.9.5; was a
    /// quarter beat, which stretched short sung notes by up to half
    /// again — a 0.10s note at tempo 100 became 0.15s). Shared by the
    /// live path and the DP result.
    private func beats(forSeconds seconds: Double) -> Double {
        let rawBeats = seconds * tempo / 60.0
        return min(8.0, max(0.125, (rawBeats * 8).rounded() / 8))
    }

    /// Rest length in beats, rounded to an eighth beat. Gaps shorter
    /// than half an eighth beat are legato, not rests, and become 0;
    /// the last note's rest is 0 so playback ends with the note.
    private func restBeats(forSeconds seconds: Double) -> Double {
        let rawBeats = seconds * tempo / 60.0
        guard rawBeats >= 0.0625 else { return 0 }
        return min(8.0, max(0.125, (rawBeats * 8).rounded() / 8))
    }

    private func finalize(_ active: ActiveNote, endingAt end: TimeInterval) {
        let seconds = end - active.start
        guard seconds >= 0.10 else { return }
        let beats = beats(forSeconds: seconds)
        let centsDeviation = active.weightSum > 0
            ? active.centsWeightedSum / active.weightSum : nil
        let confidence = active.sampleCount > 0
            ? active.confidenceSum / Double(active.sampleCount) : nil
        notes.append(MelodyNote(midi: active.midi, durationBeats: beats,
                                centsDeviation: centsDeviation,
                                confidence: confidence))
        if notes.count > 200 {
            notes.removeFirst(notes.count - 200)
        }
    }

    private func clearLiveNote() {
        liveMidi = nil
        liveFrequency = 0
        liveCents = 0
        liveClarity = 0
    }

    // MARK: - Playback

    func togglePlayback() {
        if isPlaying {
            stopPlayback()
        } else {
            playMelody()
        }
    }

    func playMelody() {
        guard !notes.isEmpty else {
            statusMessage = "There is no melody to play yet. Record a hum, play the keyboard, or load the demo melody."
            return
        }
        if isRecording { stopRecording() }
        stopPlayback()
        activatePlaybackSession()
        // Playback uses the corrected melody (per the correction strength).
        let melody = correction.notes
        synth.prepare(notes: melody, tempo: tempo)
        let currentTempo = tempo
        isPlaying = true
        playbackTask = Task { [weak self] in
            for (index, note) in melody.enumerated() {
                if Task.isCancelled { break }
                guard let self else { break }
                self.playingIndex = index
                let nextMidi = index + 1 < melody.count
                    ? melody[index + 1].midi : nil
                let timing = note.playbackTiming(tempo: currentTempo,
                                                 nextMidi: nextMidi)
                // v4.9.6: exact sung rhythm; articulation gap carved
                // inside the span, onsets never shift. v5.0.0 soft
                // articulation: shorter gaps (Models.playbackTiming)
                // and a gentler release (PianoSynth.releaseTau,
                // shared with prepare so buffers match).
                let gap = timing.span - timing.sounding
                self.synth.play(midi: note.midi, duration: timing.sounding,
                                velocity: note.velocity ?? 0.9,
                                releaseTau: PianoSynth.releaseTau(gap: gap))
                try? await Task.sleep(
                    nanoseconds: UInt64(timing.span * 1_000_000_000))
            }
            if !Task.isCancelled {
                self?.playingIndex = nil
                self?.isPlaying = false
            }
        }
    }

    func stopPlayback() {
        playbackTask?.cancel()
        playbackTask = nil
        synth.stopAll()
        playingIndex = nil
        isPlaying = false
        stopArrangement()
    }

    // MARK: - Pop band arrangement playback

    func toggleArrangementPlayback() {
        if isPlayingArrangement || isPreparingArrangement {
            stopArrangement()
        } else {
            playArrangement()
        }
    }

    func playArrangement() {
        // Stop recording first, so the last note is included in the arrangement too.
        if isRecording { stopRecording() }
        guard let arrangement else {
            statusMessage = "There is no melody to arrange yet. Record a hum or load the demo melody, and the band will join in."
            return
        }
        guard includeDrums || includeBass || includeGuitar || includeMelodyPiano else {
            statusMessage = "All instruments are muted. Turn on at least one instrument in the mixer."
            return
        }
        guard arrangement.bars <= 64 else {
            statusMessage = "The melody is too long to arrange all at once (over 64 bars). Try a shorter melody."
            return
        }
        stopPlayback()
        activatePlaybackSession()

        let currentTempo = tempo
        let melody = includeMelodyPiano
        let guitar = includeGuitar
        let bass = includeBass
        let drums = includeDrums
        isPreparingArrangement = true
        statusMessage = nil

        arrangementTask = Task { [weak self] in
            // Rendering the whole band happens in the background so the screen does not freeze.
            let rendered = await Task.detached(priority: .userInitiated) {
                BandRenderer.render(arrangement: arrangement, tempo: currentTempo,
                                    includeMelody: melody, includeGuitar: guitar,
                                    includeBass: bass, includeDrums: drums)
            }.value
            guard let self, !Task.isCancelled else { return }
            self.isPreparingArrangement = false
            self.isPlayingArrangement = true
            self.bandPlayer.play(rendered)

            // Highlight the current bar according to playback time.
            let barSeconds = 4.0 * 60.0 / max(currentTempo, 1)
            for bar in 0..<arrangement.bars {
                if Task.isCancelled { break }
                self.currentBar = bar
                try? await Task.sleep(nanoseconds: UInt64(barSeconds * 1_000_000_000))
            }
            if !Task.isCancelled {
                // Let the sound tail decay before marking playback as finished.
                try? await Task.sleep(nanoseconds: 1_200_000_000)
            }
            if !Task.isCancelled {
                self.currentBar = nil
                self.isPlayingArrangement = false
            }
        }
    }

    func stopArrangement() {
        arrangementTask?.cancel()
        arrangementTask = nil
        bandPlayer.stop()
        currentBar = nil
        isPlayingArrangement = false
        isPreparingArrangement = false
    }

    /// An alternative chord progression for the same melody, played immediately.
    func tryAnotherArrangement() {
        guard !notes.isEmpty else { return }
        arrangementVariant += 1
        playArrangement()
    }

    private func activatePlaybackSession() {
        let session = AVAudioSession.sharedInstance()
        try? session.setCategory(.playAndRecord, mode: .default,
                                 options: [.defaultToSpeaker, .allowBluetoothA2DP])
        try? session.setActive(true)
    }

    /// Tapping a keyboard key: plays it and, if the option is on, also adds it to the melody.
    func tapKey(midi: Int) {
        activatePlaybackSession()
        synth.play(midi: midi, duration: 60.0 / max(tempo, 1))
        if addKeyboardNotes && !isRecording {
            // The tapped key is at the displayed pitch; if the melody is
            // shifted to another key, store the corresponding note in the original melody.
            let stored = max(36, min(96, midi - keyShift))
            notes.append(MelodyNote(midi: stored, durationBeats: 1))
        }
    }

    func playSingleNote(_ note: MelodyNote) {
        activatePlaybackSession()
        synth.play(midi: note.midi, duration: note.durationBeats * 60.0 / max(tempo, 1))
    }

    // MARK: - Editing

    func deleteLastNote() {
        stopPlayback()
        if !notes.isEmpty { notes.removeLast() }
    }

    func deleteNote(id: UUID) {
        stopPlayback()
        notes.removeAll { $0.id == id }
        excludedCorrectionIDs.remove(id)
    }

    /// Undo/redo the off-key correction for a single note.
    func toggleCorrectionExclusion(id: UUID) {
        stopPlayback()
        if excludedCorrectionIDs.contains(id) {
            excludedCorrectionIDs.remove(id)
        } else {
            excludedCorrectionIDs.insert(id)
        }
    }

    func clearAll() {
        stopPlayback()
        arrangementVariant = 0
        excludedCorrectionIDs = []
        targetKey = nil
        notes = []
        statusMessage = nil
    }

    /// Returns to the melody's original key.
    func resetToOriginalKey() {
        targetKey = nil
    }

    func loadDemoMelody() {
        stopPlayback()
        if isRecording { stopRecording() }
        // "Ode to Joy" — E E F G…
        let demo: [(Int, Double)] = [
            (64, 1), (64, 1), (65, 1), (67, 1),
            (67, 1), (65, 1), (64, 1), (62, 1),
            (60, 1), (60, 1), (62, 1), (64, 1),
            (64, 1.5), (62, 0.5), (62, 2)
        ]
        arrangementVariant = 0
        excludedCorrectionIDs = []
        targetKey = nil
        notes = demo.map { MelodyNote(midi: $0.0, durationBeats: $0.1) }
        tempo = 100
        melodyName = "Ode to Joy"
        statusMessage = "Demo melody loaded. Hear it on the piano, or tap \"Play with the Band\" below."
        playMelody()
    }

    // MARK: - Local saving

    func saveCurrentMelody() {
        guard !notes.isEmpty else {
            statusMessage = "There is no melody to save yet."
            return
        }
        let trimmed = melodyName.trimmingCharacters(in: .whitespacesAndNewlines)
        let name = trimmed.isEmpty ? "Melody \(savedMelodies.count + 1)" : trimmed
        // Save the melody as it sounds now — including the chosen key,
        // if it was moved to another key.
        savedMelodies.insert(
            SavedMelody(name: name, notes: effectiveNotes, tempo: tempo),
            at: 0
        )
        persistSavedMelodies()
        if let targetKey {
            statusMessage = "The melody \"\(name)\" was saved on the device, in \(targetKey.displayName)."
        } else {
            statusMessage = "The melody \"\(name)\" was saved on the device."
        }
    }

    func loadSavedMelody(_ melody: SavedMelody) {
        stopPlayback()
        if isRecording { stopRecording() }
        arrangementVariant = 0
        excludedCorrectionIDs = []
        targetKey = nil
        notes = melody.notes
        tempo = melody.tempo
        melodyName = melody.name
        statusMessage = "Loaded the melody \"\(melody.name)\"."
    }

    /// Prepares for recording without starting: the home screen leads
    /// here, and the user taps the record button themselves when ready.
    func prepareForRecording() {
        if !isRecording {
            statusMessage = "Ready to record — tap \"Start Recording\" when you are ready to hum."
        }
    }

    func deleteSavedMelody(id: UUID) {
        savedMelodies.removeAll { $0.id == id }
        persistSavedMelodies()
    }

    private func loadSavedMelodies() {
        guard let data = UserDefaults.standard.data(forKey: savedKey),
              let decoded = try? JSONDecoder().decode([SavedMelody].self, from: data) else {
            return
        }
        savedMelodies = decoded
    }

    private func persistSavedMelodies() {
        if let data = try? JSONEncoder().encode(savedMelodies) {
            UserDefaults.standard.set(data, forKey: savedKey)
        }
    }

    // MARK: - Debug recording share (v4.9.3)

    /// Shares exactly what the microphone pipeline captured: a 16kHz
    /// mono WAV (the samples fed to the model) plus a JSON with the
    /// diagnostics and resulting notes. Only on an explicit tap; the
    /// recording lives in memory and in temporary files that a new
    /// recording deletes.
    func shareDebugRecording() {
        let samples = debugCapture.snapshot()
        guard !samples.isEmpty else {
            statusMessage = "There is no debug recording yet. Record a hum first."
            return
        }
        do {
            let stamp = Int(Date().timeIntervalSince1970)
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("simplay-debug-\(stamp)", isDirectory: true)
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            let wavURL = directory.appendingPathComponent("simplay-hum-debug.wav")
            let jsonURL = directory.appendingPathComponent("simplay-hum-debug.json")
            try Self.wavData(samples: samples,
                             sampleRate: Int(MLPitchEngine.sampleRate))
                .write(to: wavURL, options: .atomic)
            let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"]
                as? String ?? "?"
            let build = Bundle.main.infoDictionary?["CFBundleVersion"]
                as? String ?? "?"
            let info: [String: Any] = [
                "appVersion": version,
                "appBuild": build,
                "inputSampleRateHz": debugInputSampleRate,
                "inputChannels": debugInputChannels,
                "debugSampleRateHz": MLPitchEngine.sampleRate,
                "debugSamples": samples.count,
                "durationSeconds": Double(samples.count) / MLPitchEngine.sampleRate,
                // peakRMS is the RAW pre-gain peak (v5.0.0); the
                // WAV itself holds the gained samples the model
                // heard, with inputGain / modelPeakRMS alongside.
                "peakRMS": debugPeakRMS,
                "modelPeakRMS": debugModelPeakRMS,
                "inputGain": debugInputGain,
                "tooQuiet": debugTooQuiet,
                "avgMLConfidence": debugAvgConfidence,
                "frames": debugFrameCount,
                "segmentedNotes": debugSegmentedCount,
                "useMLDetection": debugUseML,
                "correctionStrength": debugCorrection.rawValue,
                "diagnosticsLine": diagnosticsLine ?? "",
                "resultNotes": debugResultNotes.map { note in
                    ["name": note.name, "midi": note.midi,
                     "durationBeats": note.durationBeats,
                     "restBeatsAfter": note.restBeats,
                     "durationSeconds": note.durationSeconds ?? -1,
                     "restSecondsAfter": note.restSecondsAfter ?? -1] as [String: Any]
                },
            ]
            let jsonData = try JSONSerialization.data(
                withJSONObject: info, options: [.prettyPrinted, .sortedKeys])
            try jsonData.write(to: jsonURL, options: .atomic)
            for url in debugTempURLs {
                try? FileManager.default.removeItem(at: url)
            }
            debugTempURLs = [directory]
            exportFile = ExportFile(urls: [wavURL, jsonURL])
        } catch {
            errorMessage = "Preparing the debug recording failed. Please try again."
        }
    }

    /// 16-bit PCM WAV data for mono float samples in [-1, 1].
    private nonisolated static func wavData(samples: [Float],
                                            sampleRate: Int) -> Data {
        var data = Data()
        let byteCount = samples.count * 2
        func appendString(_ string: String) {
            data.append(contentsOf: Array(string.utf8))
        }
        func appendUInt32(_ value: UInt32) {
            var little = value.littleEndian
            withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
        }
        func appendUInt16(_ value: UInt16) {
            var little = value.littleEndian
            withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
        }
        appendString("RIFF")
        appendUInt32(UInt32(36 + byteCount))
        appendString("WAVE")
        appendString("fmt ")
        appendUInt32(16)
        appendUInt16(1)                       // PCM
        appendUInt16(1)                       // mono
        appendUInt32(UInt32(sampleRate))
        appendUInt32(UInt32(sampleRate * 2))  // byte rate
        appendUInt16(2)                       // block align
        appendUInt16(16)                      // bits per sample
        appendString("data")
        appendUInt32(UInt32(byteCount))
        for sample in samples {
            let clamped = max(-1, min(1, sample))
            appendUInt16(UInt16(bitPattern: Int16(clamped * 32767)))
        }
        return data
    }

    // MARK: - MIDI export

    func exportMIDI() {
        guard !notes.isEmpty else {
            statusMessage = "There is no melody to export yet."
            return
        }
        do {
            let url = try MIDIExporter.makeMIDIFile(
                notes: correction.notes, tempo: tempo, name: melodyName
            )
            exportFile = ExportFile(urls: [url])
        } catch {
            errorMessage = "Exporting the MIDI file failed. Please try again."
        }
    }

    func exportArrangementMIDI() {
        guard let arrangement else {
            statusMessage = "There is no melody to arrange and export yet."
            return
        }
        guard includeDrums || includeBass || includeGuitar || includeMelodyPiano else {
            statusMessage = "All instruments are muted. Turn on at least one instrument in the mixer."
            return
        }
        do {
            let url = try MIDIExporter.makeArrangementMIDIFile(
                arrangement: arrangement, tempo: tempo, name: melodyName,
                includeMelody: includeMelodyPiano, includeGuitar: includeGuitar,
                includeBass: includeBass, includeDrums: includeDrums)
            exportFile = ExportFile(urls: [url])
        } catch {
            errorMessage = "Exporting the arrangement MIDI file failed. Please try again."
        }
    }
}


/// Thread-safe holder for the exact 16kHz samples fed to the model,
/// for the optional debug share. Capped at 120 seconds, memory only.
private final class DebugCapture: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [Float] = []
    private let maxSamples = 120 * 16_000

    func reset() {
        lock.lock()
        samples = []
        lock.unlock()
    }

    func append(_ newSamples: [Float]) {
        lock.lock()
        if samples.count < maxSamples {
            samples.append(contentsOf: newSamples.prefix(maxSamples - samples.count))
        }
        lock.unlock()
    }

    var sampleCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return samples.count
    }

    func snapshot() -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        return samples
    }
}

/// Wraps the audio converter so it can be captured in the microphone
/// tap: the converter is used only from the audio thread, one at a time.
private final class ConverterBox: @unchecked Sendable {
    let converter: AVAudioConverter
    init(_ converter: AVAudioConverter) { self.converter = converter }
}

/// A mailbox for ML frames: the engine writes from the inference queue,
/// the screen drains from the main thread, always in order.
private final class FrameInbox: @unchecked Sendable {
    private let lock = NSLock()
    private var frames: [PitchFrame] = []
    private var failure = false

    func append(_ newFrames: [PitchFrame], failedNow: Bool) {
        lock.lock()
        frames.append(contentsOf: newFrames)
        failure = failure || failedNow
        lock.unlock()
    }

    func drain() -> (frames: [PitchFrame], failedNow: Bool) {
        lock.lock()
        let drained = frames
        let failedNow = failure
        frames = []
        failure = false
        lock.unlock()
        return (drained, failedNow)
    }
}

/// Centralized input gain normalization before the ML model
/// (v5.0.0). A borderline-quiet take (raw peak RMS below ~0.08,
/// like the quiet debug recording at 0.04 while normal takes peak
/// around 0.34) is boosted toward a normal level so the model and
/// the envelope thresholds see what they were tuned on; a normal
/// take passes through sample-for-sample unchanged (gain stays
/// exactly 1), preserving the validated behavior.
///
/// Rules, all in this one place: gain only ever rises during a
/// recording (no pumping down mid-phrase), at most 6% per tap
/// chunk and at most x4 total, only while the chunk RMS is in
/// [0.006, 0.08) — silence/noise below 0.006 never raises the
/// gain — and it drops instantly if the boosted peak would clip.
/// The gain is ramped linearly across each chunk so there is no
/// step in the envelope. The debug capture stores the gained
/// samples (exactly what the model heard); diagnostics and the
/// level meter use the raw levels tracked here.
private final class InputGainNormalizer: @unchecked Sendable {
    private let lock = NSLock()
    private var gain: Double = 1
    private var rawPeakRMS: Double = 0
    private var latestRawRMS: Double = 0

    func reset() {
        lock.lock()
        gain = 1
        rawPeakRMS = 0
        latestRawRMS = 0
        lock.unlock()
    }

    func snapshot() -> (latestRawRMS: Double, rawPeakRMS: Double,
                        gain: Double) {
        lock.lock()
        defer { lock.unlock() }
        return (latestRawRMS, rawPeakRMS, gain)
    }

    /// Tracks the raw level without applying gain (ML off path).
    func observe(_ samples: [Float]) {
        let (rms, _) = Self.level(of: samples)
        lock.lock()
        latestRawRMS = rms
        rawPeakRMS = max(rawPeakRMS, rms)
        lock.unlock()
    }

    /// Returns the samples to feed the model (and the debug
    /// capture): unchanged at gain 1, boosted when borderline.
    func process(_ samples: [Float]) -> [Float] {
        let (rms, peak) = Self.level(of: samples)
        lock.lock()
        latestRawRMS = rms
        rawPeakRMS = max(rawPeakRMS, rms)
        let previousGain = gain
        if rms >= 0.006, rms < 0.08, rawPeakRMS > 0.01 {
            let desired = min(4.0, max(1.0, 0.14 / rawPeakRMS))
            if desired > gain {
                gain = min(desired, gain * 1.06)
            }
        }
        if peak * gain > 0.9 {
            gain = max(1.0, 0.9 / max(peak, 1e-9))
        }
        let startGain = previousGain
        let endGain = gain
        lock.unlock()
        if startGain == 1, endGain == 1 { return samples }
        return samples.enumerated().map { index, sample in
            let fraction = samples.count > 1
                ? Double(index) / Double(samples.count - 1) : 1.0
            let applied = startGain + (endGain - startGain) * fraction
            return Float(Double(sample) * applied)
        }
    }

    private static func level(of samples: [Float])
        -> (rms: Double, peak: Double) {
        guard !samples.isEmpty else { return (0, 0) }
        var sumSquares = 0.0
        var peak = 0.0
        for sample in samples {
            let value = Double(sample)
            sumSquares += value * value
            peak = max(peak, abs(value))
        }
        return ((sumSquares / Double(samples.count)).squareRoot(), peak)
    }
}
