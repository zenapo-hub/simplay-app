import Foundation

/// Pitch-detection result from one chunk of audio.
struct PitchResult: Sendable {
    var frequency: Double   // Hz
    var clarity: Double     // 0...1 — how "clean" and periodic the pitch is
    var rms: Double         // audio level
}

/// Pitch detection by normalized autocorrelation (YIN-style).
///
/// Suited to the app's three kinds of input:
/// - Humming: low (roughly 70–300 Hz) and rich in harmonics.
/// - Singing "la la la": medium (roughly 150–800 Hz).
/// - Whistling: high (roughly 600–3500 Hz) and almost a pure sine.
///   The high ceiling matters in version 3: the ML model is limited to about 2,094 Hz,
///   and autocorrelation is the fallback for whistling above that.
///
/// Silence and noise are rejected by level (RMS) and clarity.
/// Octave errors are reduced by choosing the earliest peak
/// that is close enough to the strongest peak (so we don't "jump" to double the period).
enum PitchDetector {
    static let minFrequency = 60.0
    static let maxFrequency = 3500.0
    static let minRMS = 0.006
    static let minClarity = 0.72

    static func analyze(samples: [Float], sampleRate: Double) -> PitchResult? {
        let count = samples.count
        guard count >= 512, sampleRate > 0 else { return nil }

        // Removing the mean (DC) and computing the level.
        var mean: Double = 0
        for sample in samples { mean += Double(sample) }
        mean /= Double(count)

        var signal = [Double](repeating: 0, count: count)
        var sumSquares: Double = 0
        for i in 0..<count {
            let value = Double(samples[i]) - mean
            signal[i] = value
            sumSquares += value * value
        }
        let rms = (sumSquares / Double(count)).squareRoot()
        guard rms >= minRMS else { return nil }

        // Cumulative sums of squares, to normalize each lag in constant time.
        var prefixSquares = [Double](repeating: 0, count: count + 1)
        for i in 0..<count {
            prefixSquares[i + 1] = prefixSquares[i] + signal[i] * signal[i]
        }

        let minLag = max(2, Int(sampleRate / maxFrequency))
        let maxLag = min(Int(sampleRate / minFrequency), count / 2)
        guard maxLag > minLag + 2 else { return nil }

        // Normalized autocorrelation for every possible lag.
        var correlation = [Double](repeating: 0, count: maxLag + 2)
        for lag in minLag...maxLag {
            let overlap = count - lag
            var sum: Double = 0
            for i in 0..<overlap {
                sum += signal[i] * signal[i + lag]
            }
            let energyA = prefixSquares[overlap]
            let energyB = prefixSquares[count] - prefixSquares[lag]
            let denominator = (energyA * energyB).squareRoot()
            correlation[lag] = denominator > 0 ? sum / denominator : 0
        }

        // The strongest peak.
        var bestLag = minLag
        var bestValue = correlation[minLag]
        for lag in minLag...maxLag where correlation[lag] > bestValue {
            bestValue = correlation[lag]
            bestLag = lag
        }
        guard bestValue >= minClarity else { return nil }

        // Octave correction: if there is an earlier peak that is almost as strong as
        // the best peak, it is the true period — and the later peak
        // is double it (an octave too low).
        var chosenLag = bestLag
        if bestLag > minLag + 2 {
            let threshold = bestValue * 0.92
            for lag in (minLag + 1)..<bestLag {
                let isPeak = correlation[lag] >= correlation[lag - 1]
                    && correlation[lag] >= correlation[lag + 1]
                if isPeak && correlation[lag] >= threshold {
                    chosenLag = lag
                    break
                }
            }
        }

        // Parabolic interpolation around the peak, for better-than-one-sample accuracy.
        var refinedLag = Double(chosenLag)
        if chosenLag > minLag && chosenLag < maxLag {
            let left = correlation[chosenLag - 1]
            let center = correlation[chosenLag]
            let right = correlation[chosenLag + 1]
            let denominator = left - 2 * center + right
            if denominator != 0 {
                let shift = 0.5 * (left - right) / denominator
                if shift.isFinite && abs(shift) <= 1 {
                    refinedLag += shift
                }
            }
        }

        let frequency = sampleRate / refinedLag
        guard frequency >= minFrequency && frequency <= maxFrequency else { return nil }

        return PitchResult(
            frequency: frequency,
            clarity: min(1, max(0, correlation[chosenLag])),
            rms: rms
        )
    }
}
