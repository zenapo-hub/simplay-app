import AVFoundation
import Foundation

/// Song-import errors, with a message for the screen.
enum SongImportError: Error, Sendable {
    case invalidURL
    case notHTTPS
    case network
    case httpStatus(Int)
    case notAudio
    case tooLarge
    case cannotDecode
    case noChordsFound
    case searchFailed

    var message: String {
        switch self {
        case .invalidURL:
            return "That link doesn't look valid. Paste a full link starting with https:// that leads directly to an audio file (MP3, M4A, or WAV)."
        case .notHTTPS:
            return "Only secure (https) links are supported. Try the same link with https at the start."
        case .network:
            return "The download failed — there may be no internet connection, or the server isn't responding. Check your connection and try again."
        case .httpStatus(let code):
            return "The server returned an error (\(code)). The link may have expired or may require signing in."
        case .notAudio:
            return "That link doesn't lead to a direct audio file. You need a link that points to an MP3/M4A/WAV file itself — not a YouTube, Spotify, or other web page."
        case .tooLarge:
            return "The file is too large (over 80MB). Try a shorter or more compressed file."
        case .cannotDecode:
            return "I couldn't read the audio file. The format may not be supported — MP3, M4A, and WAV work best."
        case .noChordsFound:
            return "No clear chords were detected in the track. A full song is a mix of instruments and voices — try a track with clear harmony (guitar or piano), or another song."
        case .searchFailed:
            return "The search failed. Check your internet connection and try again."
        }
    }
}

// MARK: - Song search (Apple's iTunes Search API, no key needed)

/// One search result: a song with a link to Apple's official
/// 30-second preview, which is downloaded and analyzed.
struct SongSearchResult: Identifiable, Sendable {
    var id: String
    var title: String
    var artist: String
    var album: String?
    var previewURL: URL
    var artworkURL: URL?
}

enum ITunesSearch {
    private struct Response: Decodable {
        struct Item: Decodable {
            var trackId: Int?
            var trackName: String?
            var artistName: String?
            var collectionName: String?
            var previewUrl: String?
            var artworkUrl100: String?
        }
        var results: [Item]
    }

    static func search(term: String) async throws -> [SongSearchResult] {
        var components = URLComponents()
        components.scheme = "https"
        components.host = "itunes.apple.com"
        components.path = "/search"
        components.queryItems = [
            URLQueryItem(name: "term", value: term),
            URLQueryItem(name: "media", value: "music"),
            URLQueryItem(name: "entity", value: "song"),
            URLQueryItem(name: "limit", value: "25"),
        ]
        guard let url = components.url else { throw SongImportError.searchFailed }

        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await URLSession.shared.data(from: url)
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as URLError where error.code == .cancelled {
            throw CancellationError()
        } catch {
            throw SongImportError.searchFailed
        }
        if let http = response as? HTTPURLResponse, http.statusCode != 200 {
            throw SongImportError.searchFailed
        }
        guard let decoded = try? JSONDecoder().decode(Response.self, from: data) else {
            throw SongImportError.searchFailed
        }
        return decoded.results.compactMap { item in
            guard let preview = item.previewUrl,
                  let previewURL = URL(string: preview),
                  let title = item.trackName, !title.isEmpty else {
                return nil
            }
            return SongSearchResult(
                id: item.trackId.map(String.init) ?? preview,
                title: title,
                artist: item.artistName ?? "",
                album: item.collectionName,
                previewURL: previewURL,
                artworkURL: item.artworkUrl100.flatMap { URL(string: $0) })
        }
    }
}

// MARK: - Downloading an audio file

enum AudioDownloader {
    private static let maxBytes: Int64 = 80 * 1024 * 1024
    private static let audioExtensions: Set<String> =
        ["mp3", "m4a", "wav", "aac", "aiff", "aif", "caf", "mp4"]

    /// Downloads an audio file from a direct link to a temporary
    /// file, with checks: https only, a reasonable size, and
    /// content that looks like audio rather than a web page.
    /// No attempt is made to bypass protections: YouTube/Spotify
    /// links won't work here, by design — only direct links to an
    /// audio file.
    static func download(from url: URL) async throws -> URL {
        guard url.scheme?.lowercased() == "https" else {
            throw SongImportError.notHTTPS
        }
        let downloaded: URL
        let response: URLResponse
        do {
            (downloaded, response) = try await URLSession.shared.download(from: url)
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as URLError where error.code == .cancelled {
            throw CancellationError()
        } catch {
            throw SongImportError.network
        }

        if let http = response as? HTTPURLResponse,
           !(200..<300).contains(http.statusCode) {
            try? FileManager.default.removeItem(at: downloaded)
            throw SongImportError.httpStatus(http.statusCode)
        }

        let contentType = (response.mimeType ?? "").lowercased()
        let pathExtension = url.pathExtension.lowercased()
        let looksLikeAudio = contentType.hasPrefix("audio/")
            || contentType == "application/octet-stream"
            || audioExtensions.contains(pathExtension)
        guard looksLikeAudio, !contentType.contains("text/html") else {
            try? FileManager.default.removeItem(at: downloaded)
            throw SongImportError.notAudio
        }

        let attributes = try? FileManager.default.attributesOfItem(atPath: downloaded.path)
        let size = (attributes?[.size] as? NSNumber)?.int64Value ?? 0
        guard size > 0 else {
            try? FileManager.default.removeItem(at: downloaded)
            throw SongImportError.notAudio
        }
        guard size <= maxBytes else {
            try? FileManager.default.removeItem(at: downloaded)
            throw SongImportError.tooLarge
        }

        // AVAudioFile also identifies the format by extension, so
        // give the temporary file the right extension based on the
        // link or content type.
        let ext = audioExtensions.contains(pathExtension)
            ? pathExtension
            : extensionForMimeType(contentType)
        let destination = FileManager.default.temporaryDirectory
            .appendingPathComponent("import-\(UUID().uuidString).\(ext)")
        do {
            try FileManager.default.moveItem(at: downloaded, to: destination)
        } catch {
            try? FileManager.default.removeItem(at: downloaded)
            throw SongImportError.network
        }
        return destination
    }

    private static func extensionForMimeType(_ mimeType: String) -> String {
        switch mimeType {
        case "audio/mpeg", "audio/mp3": return "mp3"
        case "audio/wav", "audio/x-wav", "audio/wave": return "wav"
        case "audio/aac": return "aac"
        case "audio/aiff", "audio/x-aiff": return "aiff"
        default: return "m4a"
        }
    }
}

// MARK: - Decoding audio to 16kHz mono

enum AudioFileDecoder {
    /// Up to one minute of audio is analyzed. Beyond that, it is
    /// cut and the user is told.
    static let maxSeconds = 60.0

    struct Decoded: Sendable {
        var samples: [Float]      // 16kHz mono
        var durationSeconds: Double
        var truncated: Bool
    }

    /// Reads an audio file (MP3/M4A/WAV and more) with
    /// AVFoundation, mixes it to mono, and converts it to 16kHz —
    /// exactly what the detection engine expects.
    static func decode(url: URL,
                       progress: @Sendable (Double) -> Void) throws -> Decoded {
        let file: AVAudioFile
        do {
            file = try AVAudioFile(forReading: url)
        } catch {
            throw SongImportError.cannotDecode
        }
        let format = file.processingFormat
        let sampleRate = format.sampleRate
        guard sampleRate > 0, file.length > 0 else {
            throw SongImportError.cannotDecode
        }
        let duration = Double(file.length) / sampleRate
        let capFrames = AVAudioFramePosition(maxSeconds * sampleRate)
        let framesToRead = min(file.length, capFrames)
        let truncated = file.length > capFrames

        // Read in one-second chunks, mixing to mono along the way.
        var mono: [Float] = []
        mono.reserveCapacity(Int(framesToRead))
        let chunkFrames = AVAudioFrameCount(sampleRate)
        while file.framePosition < framesToRead {
            if Task.isCancelled { throw CancellationError() }
            let remaining = AVAudioFrameCount(framesToRead - file.framePosition)
            let wanted = min(chunkFrames, remaining)
            guard let buffer = AVAudioPCMBuffer(pcmFormat: format,
                                                frameCapacity: wanted) else {
                throw SongImportError.cannotDecode
            }
            do {
                try file.read(into: buffer, frameCount: wanted)
            } catch {
                throw SongImportError.cannotDecode
            }
            let frames = Int(buffer.frameLength)
            guard frames > 0, let channels = buffer.floatChannelData else { break }
            let channelCount = Int(format.channelCount)
            if channelCount == 1 {
                mono.append(contentsOf: UnsafeBufferPointer(start: channels[0],
                                                            count: frames))
            } else {
                let scale = 1.0 / Float(channelCount)
                for index in 0..<frames {
                    var sum: Float = 0
                    for channel in 0..<channelCount {
                        sum += channels[channel][index]
                    }
                    mono.append(sum * scale)
                }
            }
            progress(min(1, Double(file.framePosition) / Double(framesToRead)))
        }
        guard !mono.isEmpty else { throw SongImportError.cannotDecode }

        // Gentle normalization: commercial songs are much louder
        // than a quiet recording, and the detection model is used
        // to moderate levels. Bring the peak to 0.9.
        var peak: Float = 0
        for sample in mono { peak = max(peak, abs(sample)) }
        if peak > 0.9 {
            let gain = 0.9 / peak
            for index in mono.indices { mono[index] *= gain }
        }

        let samples16k = try resampleTo16k(mono: mono, fromSampleRate: sampleRate)
        return Decoded(samples: samples16k,
                       durationSeconds: duration,
                       truncated: truncated)
    }

    private static func resampleTo16k(mono: [Float],
                                      fromSampleRate sampleRate: Double) throws -> [Float] {
        if abs(sampleRate - MLPitchEngine.sampleRate) < 1 {
            return mono
        }
        guard let sourceFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: sampleRate,
                channels: 1, interleaved: false),
              let targetFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: MLPitchEngine.sampleRate,
                channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: sourceFormat, to: targetFormat)
        else {
            throw SongImportError.cannotDecode
        }

        // Feed the converter in chunks: on each call it asks for
        // more input, and only when the samples run out do we mark
        // the end of the stream. That way no part of the audio is
        // lost, even in long files.
        var output: [Float] = []
        output.reserveCapacity(
            Int(Double(mono.count) * MLPitchEngine.sampleRate / sampleRate) + 4096)
        // State in a box, so the converter's closure doesn't
        // capture and mutate a local var (not allowed in a
        // concurrent closure in Swift 6).
        final class OffsetBox { var offset = 0 }
        let offsetBox = OffsetBox()
        let inputChunkFrames = 16_384
        while true {
            if Task.isCancelled { throw CancellationError() }
            guard let chunk = AVAudioPCMBuffer(pcmFormat: targetFormat,
                                               frameCapacity: 16_384) else {
                throw SongImportError.cannotDecode
            }
            var conversionError: NSError?
            let status = converter.convert(to: chunk, error: &conversionError) { _, outStatus in
                guard offsetBox.offset < mono.count,
                      let input = AVAudioPCMBuffer(
                        pcmFormat: sourceFormat,
                        frameCapacity: AVAudioFrameCount(inputChunkFrames)),
                      let channel = input.floatChannelData?[0] else {
                    outStatus.pointee = .endOfStream
                    return nil
                }
                let count = min(inputChunkFrames, mono.count - offsetBox.offset)
                mono.withUnsafeBufferPointer { source in
                    if let base = source.baseAddress {
                        channel.update(from: base + offsetBox.offset, count: count)
                    }
                }
                input.frameLength = AVAudioFrameCount(count)
                offsetBox.offset += count
                outStatus.pointee = .haveData
                return input
            }
            if status == .error || conversionError != nil {
                throw SongImportError.cannotDecode
            }
            if chunk.frameLength > 0, let channel = chunk.floatChannelData?[0] {
                output.append(contentsOf: UnsafeBufferPointer(
                    start: channel, count: Int(chunk.frameLength)))
            }
            if status == .endOfStream {
                break
            }
            if chunk.frameLength == 0 && offsetBox.offset >= mono.count {
                break
            }
        }
        guard !output.isEmpty else { throw SongImportError.cannotDecode }
        return output
    }
}

// MARK: - The full import pipeline

struct ImportOutcome: Sendable {
    /// The guitar chord progression — the import's only result.
    var chords: [DetectedChordSegment]
    var truncatedAudio: Bool
    var durationSeconds: Double
}

/// Connects download/file → decoding → chord detection. Runs in
/// the background; progress is reported as 0 to 1 across all
/// stages together.
enum SongImporter {
    static func analyzeFile(url: URL,
                            progress: @Sendable (Double) -> Void)
        async throws -> ImportOutcome {
        let decoded = try AudioFileDecoder.decode(url: url) { fraction in
            progress(fraction * 0.25)
        }
        let chords = try ChordDetector.detect(samples: decoded.samples) { fraction in
            progress(0.25 + fraction * 0.75)
        }
        guard !chords.isEmpty else {
            throw SongImportError.noChordsFound
        }
        return ImportOutcome(chords: chords,
                             truncatedAudio: decoded.truncated,
                             durationSeconds: decoded.durationSeconds)
    }

    static func analyzeDownload(url: URL,
                                progress: @Sendable (Double) -> Void)
        async throws -> ImportOutcome {
        let fileURL = try await AudioDownloader.download(from: url)
        defer { try? FileManager.default.removeItem(at: fileURL) }
        return try await analyzeFile(url: fileURL, progress: progress)
    }
}
