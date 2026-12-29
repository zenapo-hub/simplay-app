import AVFoundation
import Foundation

/// Rendered audio of the whole arrangement, stereo, ready to play.
struct RenderedAudio: Sendable {
    var left: [Float]
    var right: [Float]
    var sampleRate: Double
}

/// Deterministic noise (same seed = same sound on every playback).
private struct SeededNoise {
    private var state: UInt32

    init(seed: UInt32) {
        state = seed == 0 ? 0x1234_5678 : seed
    }

    mutating func next() -> Double {
        state = state &* 1_664_525 &+ 1_013_904_223
        return Double(state >> 9) / 8_388_608.0 - 1.0
    }
}

/// Renders the whole pop band in advance into a single mixed buffer, so all
/// instruments stay perfectly in sync. All instruments are synthesized — no samples.
enum BandRenderer {
    static let sampleRate = 44_100.0

    static func render(arrangement: Arrangement,
                       tempo: Double,
                       includeMelody: Bool,
                       includeGuitar: Bool,
                       includeBass: Bool,
                       includeDrums: Bool) -> RenderedAudio {
        let secondsPerBeat = 60.0 / max(tempo, 1)
        let tailSeconds = 1.6
        let totalSeconds = arrangement.totalBeats * secondsPerBeat + tailSeconds
        let frameCount = max(1, Int(totalSeconds * sampleRate))
        var left = [Float](repeating: 0, count: frameCount)
        var right = [Float](repeating: 0, count: frameCount)

        if includeMelody {
            for event in arrangement.melodyEvents {
                renderPiano(event: event, secondsPerBeat: secondsPerBeat,
                            gain: 0.50, pan: 0, left: &left, right: &right)
            }
        }
        if includeGuitar {
            for event in arrangement.guitarEvents {
                if event.kind == .guitarMuted {
                    renderMutedStrum(event: event, secondsPerBeat: secondsPerBeat,
                                     gain: 0.20, pan: -0.2, left: &left, right: &right)
                } else {
                    renderGuitarPluck(event: event, secondsPerBeat: secondsPerBeat,
                                      gain: 0.30, pan: -0.2, left: &left, right: &right)
                }
            }
        }
        if includeBass {
            for event in arrangement.bassEvents {
                renderBass(event: event, secondsPerBeat: secondsPerBeat,
                           gain: 0.52, pan: 0, left: &left, right: &right)
            }
        }
        if includeDrums {
            for event in arrangement.drumEvents {
                renderDrum(event: event, secondsPerBeat: secondsPerBeat,
                           left: &left, right: &right)
            }
        }

        addReverb(left: &left, right: &right)
        normalize(left: &left, right: &right)
        return RenderedAudio(left: left, right: right, sampleRate: sampleRate)
    }

    // MARK: Mixing helpers

    private static func panGains(_ pan: Double) -> (left: Double, right: Double) {
        // Approximately equal-power panning.
        let angle = (pan + 1.0) * Double.pi / 4.0
        return (cos(angle), sin(angle))
    }

    private static func startFrame(event: TrackEvent, secondsPerBeat: Double) -> Int {
        max(0, Int(event.startBeat * secondsPerBeat * sampleRate))
    }

    private static func seed(for event: TrackEvent) -> UInt32 {
        let value = Int(event.startBeat * 480) * 31 + event.midi * 101 + 12_345
        return UInt32(truncatingIfNeeded: value) | 1
    }

    // MARK: Piano (melody)

    private static func renderPiano(event: TrackEvent, secondsPerBeat: Double,
                                    gain: Double, pan: Double,
                                    left: inout [Float], right: inout [Float]) {
        let start = startFrame(event: event, secondsPerBeat: secondsPerBeat)
        let gateSeconds = event.durationBeats * secondsPerBeat
        // v4.9.5: shorter tail (was 1.2s), matching PianoSynth, so
        // rests between phrases stay silent in the arrangement too.
        let totalSeconds = min(gateSeconds + 0.55, 8.0)
        let frames = min(Int(totalSeconds * sampleRate), left.count - start)
        guard frames > 0 else { return }

        let fundamental = NoteNames.frequency(midi: event.midi)
        let baseTau = min(2.4, max(0.65, 190.0 / fundamental))
        let harmonicCount = 6
        var phases = [Double](repeating: 0, count: harmonicCount)
        var amplitudes: [Double] = []
        var decays: [Double] = []
        var phaseSteps: [Double] = []
        for harmonic in 1...harmonicCount {
            let number = Double(harmonic)
            let frequency = fundamental * number
                * (1.0 + 0.00018 * number * number).squareRoot()
            phaseSteps.append(2.0 * Double.pi * frequency / sampleRate)
            amplitudes.append(pow(0.58, number - 1) / number.squareRoot())
            let tau = baseTau / (1.0 + 0.55 * (number - 1))
            decays.append(exp(-1.0 / (tau * sampleRate)))
        }
        let releaseDecay = exp(-1.0 / (0.14 * sampleRate))
        var release = 1.0
        let gains = panGains(pan)
        let level = gain * event.velocity * 0.42

        for frame in 0..<frames {
            let time = Double(frame) / sampleRate
            let attack = min(1.0, time / 0.005)
            if time > gateSeconds { release *= releaseDecay }
            var value = 0.0
            for harmonic in 0..<harmonicCount {
                if phaseSteps[harmonic] > Double.pi { continue }
                value += amplitudes[harmonic] * sin(phases[harmonic])
                phases[harmonic] += phaseSteps[harmonic]
                amplitudes[harmonic] *= decays[harmonic]
            }
            let sample = Float(value * attack * release * level)
            left[start + frame] += sample * Float(gains.left)
            right[start + frame] += sample * Float(gains.right)
        }
    }

    // MARK: Bass

    private static func renderBass(event: TrackEvent, secondsPerBeat: Double,
                                   gain: Double, pan: Double,
                                   left: inout [Float], right: inout [Float]) {
        let start = startFrame(event: event, secondsPerBeat: secondsPerBeat)
        let gateSeconds = max(event.durationBeats * secondsPerBeat, 0.08)
        let frames = min(Int((gateSeconds + 0.05) * sampleRate), left.count - start)
        guard frames > 0 else { return }

        let frequency = NoteNames.frequency(midi: event.midi)
        let phaseStep = frequency / sampleRate
        var phase = 0.0
        var subPhase = 0.0
        var lowpassState = 0.0
        // Simple low-pass filter, cutoff around 650 Hz.
        let alpha = 1.0 - exp(-2.0 * Double.pi * 650.0 / sampleRate)
        var envelope = 0.0
        let envelopeDecay = exp(-1.0 / (0.35 * sampleRate))
        let gains = panGains(pan)
        let level = gain * event.velocity

        for frame in 0..<frames {
            let time = Double(frame) / sampleRate
            // Envelope: fast attack, decay to a sustain level, short release at the end.
            if frame == 0 { envelope = 1.0 }
            envelope = 0.65 + (envelope - 0.65) * envelopeDecay
            var env = envelope * min(1.0, time / 0.005)
            let remaining = gateSeconds - time
            if remaining < 0.03 {
                env *= max(0, remaining / 0.03)
            }

            phase += phaseStep
            if phase >= 1.0 { phase -= 1.0 }
            subPhase += 2.0 * Double.pi * frequency / sampleRate
            let saw = 2.0 * phase - 1.0
            lowpassState += alpha * (saw - lowpassState)
            let value = lowpassState * 0.8 + sin(subPhase) * 0.55
            let sample = Float(value * env * level)
            left[start + frame] += sample * Float(gains.left)
            right[start + frame] += sample * Float(gains.right)
        }
    }

    // MARK: Guitar (Karplus-Strong)

    private static func renderGuitarPluck(event: TrackEvent, secondsPerBeat: Double,
                                          gain: Double, pan: Double,
                                          left: inout [Float], right: inout [Float]) {
        let start = startFrame(event: event, secondsPerBeat: secondsPerBeat)
        let gateSeconds = event.durationBeats * secondsPerBeat
        let totalSeconds = min(gateSeconds + 0.9, 2.2)
        let frames = min(Int(totalSeconds * sampleRate), left.count - start)
        guard frames > 0 else { return }

        let frequency = NoteNames.frequency(midi: event.midi)
        let delayLength = max(2, Int((sampleRate / frequency).rounded()))
        var noise = SeededNoise(seed: seed(for: event))
        var delay = [Double](repeating: 0, count: delayLength)
        for index in delay.indices {
            delay[index] = noise.next()
        }
        // Smoothing the initial noise gives a warmer string sound.
        for _ in 0..<2 {
            var previous = delay[delayLength - 1]
            for index in delay.indices {
                let current = delay[index]
                delay[index] = 0.5 * (current + previous)
                previous = current
            }
        }

        let gains = panGains(pan)
        let level = gain * event.velocity
        var index = 0
        for frame in 0..<frames {
            let current = delay[index]
            let next = delay[(index + 1) % delayLength]
            delay[index] = 0.996 * 0.5 * (current + next)
            index = (index + 1) % delayLength

            let time = Double(frame) / sampleRate
            var env = 1.0
            let remaining = totalSeconds - time
            if remaining < 0.05 {
                env = max(0, remaining / 0.05)
            }
            let sample = Float(current * env * level)
            left[start + frame] += sample * Float(gains.left)
            right[start + frame] += sample * Float(gains.right)
        }
    }

    private static func renderMutedStrum(event: TrackEvent, secondsPerBeat: Double,
                                         gain: Double, pan: Double,
                                         left: inout [Float], right: inout [Float]) {
        let start = startFrame(event: event, secondsPerBeat: secondsPerBeat)
        let frames = min(Int(0.07 * sampleRate), left.count - start)
        guard frames > 0 else { return }
        var noise = SeededNoise(seed: seed(for: event))
        var lowpassState = 0.0
        let gains = panGains(pan)
        let decay = exp(-1.0 / (0.018 * sampleRate))
        var envelope = 1.0
        for frame in 0..<frames {
            lowpassState += 0.35 * (noise.next() - lowpassState)
            envelope *= decay
            let sample = Float(lowpassState * envelope * gain * event.velocity)
            left[start + frame] += sample * Float(gains.left)
            right[start + frame] += sample * Float(gains.right)
        }
    }

    // MARK: Drums

    private static func renderDrum(event: TrackEvent, secondsPerBeat: Double,
                                   left: inout [Float], right: inout [Float]) {
        switch event.midi {
        case 36:
            renderKick(event: event, secondsPerBeat: secondsPerBeat,
                       left: &left, right: &right)
        case 38:
            renderSnare(event: event, secondsPerBeat: secondsPerBeat,
                        left: &left, right: &right)
        case 42:
            renderHat(event: event, secondsPerBeat: secondsPerBeat, open: false,
                      left: &left, right: &right)
        case 46:
            renderHat(event: event, secondsPerBeat: secondsPerBeat, open: true,
                      left: &left, right: &right)
        case 49:
            renderCrash(event: event, secondsPerBeat: secondsPerBeat,
                        left: &left, right: &right)
        default:
            break
        }
    }

    private static func renderKick(event: TrackEvent, secondsPerBeat: Double,
                                   left: inout [Float], right: inout [Float]) {
        let start = startFrame(event: event, secondsPerBeat: secondsPerBeat)
        let frames = min(Int(0.35 * sampleRate), left.count - start)
        guard frames > 0 else { return }
        var phase = 0.0
        let decay = exp(-1.0 / (0.09 * sampleRate))
        var envelope = 1.0
        let level = 0.95 * event.velocity
        for frame in 0..<frames {
            let time = Double(frame) / sampleRate
            // Pitch dropping from 150 Hz to 45 Hz, like a stretched drum skin.
            let frequency = 45.0 + 105.0 * exp(-time / 0.035)
            phase += 2.0 * Double.pi * frequency / sampleRate
            envelope *= decay
            let click = frame < 90 ? (1.0 - Double(frame) / 90.0) * 0.25 : 0
            let sample = Float((sin(phase) * envelope + click * envelope) * level)
            left[start + frame] += sample * 0.707
            right[start + frame] += sample * 0.707
        }
    }

    private static func renderSnare(event: TrackEvent, secondsPerBeat: Double,
                                    left: inout [Float], right: inout [Float]) {
        let start = startFrame(event: event, secondsPerBeat: secondsPerBeat)
        let frames = min(Int(0.28 * sampleRate), left.count - start)
        guard frames > 0 else { return }
        var noise = SeededNoise(seed: seed(for: event))
        var previousNoise = 0.0
        var highpassState = 0.0
        let noiseDecay = exp(-1.0 / (0.07 * sampleRate))
        let bodyDecay = exp(-1.0 / (0.045 * sampleRate))
        var noiseEnvelope = 1.0
        var bodyEnvelope = 1.0
        var bodyPhase = 0.0
        let level = 0.55 * event.velocity
        for frame in 0..<frames {
            let raw = noise.next()
            // Simple high-pass for the snare noise.
            highpassState = 0.82 * (highpassState + raw - previousNoise)
            previousNoise = raw
            noiseEnvelope *= noiseDecay
            bodyEnvelope *= bodyDecay
            bodyPhase += 2.0 * Double.pi * 190.0 / sampleRate
            let value = highpassState * noiseEnvelope
                + sin(bodyPhase) * bodyEnvelope * 0.6
            let sample = Float(value * level)
            left[start + frame] += sample * 0.707
            right[start + frame] += sample * 0.707
        }
    }

    private static func renderHat(event: TrackEvent, secondsPerBeat: Double, open: Bool,
                                  left: inout [Float], right: inout [Float]) {
        let start = startFrame(event: event, secondsPerBeat: secondsPerBeat)
        let duration = open ? 0.35 : 0.06
        let frames = min(Int(duration * sampleRate), left.count - start)
        guard frames > 0 else { return }
        var noise = SeededNoise(seed: seed(for: event))
        var previousNoise = 0.0
        var highpassState = 0.0
        let tau = open ? 0.11 : 0.016
        let decay = exp(-1.0 / (tau * sampleRate))
        var envelope = 1.0
        let gains = panGains(0.2)
        let level = 0.30 * event.velocity
        for frame in 0..<frames {
            let raw = noise.next()
            highpassState = 0.92 * (highpassState + raw - previousNoise)
            previousNoise = raw
            envelope *= decay
            let sample = Float(highpassState * envelope * level)
            left[start + frame] += sample * Float(gains.left)
            right[start + frame] += sample * Float(gains.right)
        }
    }

    private static func renderCrash(event: TrackEvent, secondsPerBeat: Double,
                                    left: inout [Float], right: inout [Float]) {
        let start = startFrame(event: event, secondsPerBeat: secondsPerBeat)
        let frames = min(Int(1.4 * sampleRate), left.count - start)
        guard frames > 0 else { return }
        var noise = SeededNoise(seed: seed(for: event))
        var previousNoise = 0.0
        var highpassState = 0.0
        let decay = exp(-1.0 / (0.45 * sampleRate))
        var envelope = 1.0
        let gains = panGains(0.15)
        let level = 0.32 * event.velocity
        for frame in 0..<frames {
            let raw = noise.next()
            highpassState = 0.90 * (highpassState + raw - previousNoise)
            previousNoise = raw
            envelope *= decay
            let sample = Float(highpassState * envelope * level)
            left[start + frame] += sample * Float(gains.left)
            right[start + frame] += sample * Float(gains.right)
        }
    }

    // MARK: Reverb and normalization

    /// Light room reverb from parallel comb filters, which glues the band together.
    private static func addReverb(left: inout [Float], right: inout [Float]) {
        let wet: Float = 0.10
        let feedback: Float = 0.55
        let delaySeconds = [0.0297, 0.0371, 0.0411, 0.0437]

        func process(channel: inout [Float], scale: Double) {
            let dry = channel
            var wetSignal = [Float](repeating: 0, count: channel.count)
            for delay in delaySeconds {
                let delayFrames = max(1, Int(delay * scale * sampleRate))
                var comb = [Float](repeating: 0, count: channel.count)
                for frame in delayFrames..<channel.count {
                    comb[frame] = dry[frame - delayFrames] + feedback * comb[frame - delayFrames]
                    wetSignal[frame] += comb[frame] * 0.25
                }
            }
            for frame in channel.indices {
                channel[frame] += wet * wetSignal[frame]
            }
        }

        process(channel: &left, scale: 1.0)
        process(channel: &right, scale: 1.03)
    }

    private static func normalize(left: inout [Float], right: inout [Float]) {
        var peak: Float = 0
        for sample in left { peak = max(peak, abs(sample)) }
        for sample in right { peak = max(peak, abs(sample)) }
        let target: Float = 0.92
        let gain: Float = peak > target ? target / peak : 0.9
        for index in left.indices { left[index] *= gain }
        for index in right.indices { right[index] *= gain }
    }
}

/// Plays one rendered arrangement buffer, from start to finish.
final class BandPlayer {
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private var format: AVAudioFormat?

    init() {
        format = AVAudioFormat(standardFormatWithSampleRate: BandRenderer.sampleRate,
                               channels: 2)
        guard let format else { return }
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
        engine.mainMixerNode.outputVolume = 0.95
    }

    func play(_ audio: RenderedAudio) {
        guard let format,
              let buffer = AVAudioPCMBuffer(pcmFormat: format,
                                            frameCapacity: AVAudioFrameCount(audio.left.count)),
              let channels = buffer.floatChannelData else {
            return
        }
        buffer.frameLength = AVAudioFrameCount(audio.left.count)
        for index in audio.left.indices {
            channels[0][index] = audio.left[index]
            channels[1][index] = audio.right[index]
        }

        if !engine.isRunning {
            engine.prepare()
            do {
                try engine.start()
            } catch {
                return
            }
        }
        player.stop()
        player.scheduleBuffer(buffer, at: nil, options: [], completionHandler: nil)
        player.play()
    }

    func stop() {
        player.stop()
    }
}
