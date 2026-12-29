import SwiftUI

/// A two-octave piano keyboard (C4 to B5).
/// Keys light up during microphone detection and during playback,
/// and can also be played by tapping them.
///
/// Note: the keyboard is always left to right (low on the left, high on the right),
/// even when the interface is right to left.
struct PianoKeyboardView: View {
    let liveMidi: Int?
    let playingMidi: Int?
    let onTapKey: (Int) -> Void

    private let range = 60...83 // C4 ... B5

    private var whiteKeys: [Int] {
        range.filter { !NoteNames.isBlackKey(midi: $0) }
    }

    private var blackKeys: [Int] {
        range.filter { NoteNames.isBlackKey(midi: $0) }
    }

    var body: some View {
        GeometryReader { geometry in
            let whiteWidth = geometry.size.width / CGFloat(whiteKeys.count)
            let blackWidth = whiteWidth * 0.62
            let height = geometry.size.height

            ZStack(alignment: .topLeading) {
                // White keys
                HStack(spacing: 1) {
                    ForEach(whiteKeys, id: \.self) { midi in
                        Button {
                            onTapKey(midi)
                        } label: {
                            VStack {
                                Spacer()
                                if midi % 12 == 0 {
                                    Text(NoteNames.name(midi: midi))
                                        .font(.caption2)
                                        .foregroundColor(.gray)
                                        .padding(.bottom, 6)
                                }
                            }
                            .frame(width: whiteWidth - 1, height: height)
                            .background(keyColor(midi: midi, isBlack: false))
                            .clipShape(RoundedRectangle(cornerRadius: 4))
                            .overlay(
                                RoundedRectangle(cornerRadius: 4)
                                    .stroke(Color.gray.opacity(0.4), lineWidth: 0.5)
                            )
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(NoteNames.name(midi: midi))
                    }
                }

                // Black keys above the white ones
                ForEach(blackKeys, id: \.self) { midi in
                    let whitesBefore = whiteKeys.filter { $0 < midi }.count
                    Button {
                        onTapKey(midi)
                    } label: {
                        RoundedRectangle(cornerRadius: 3)
                            .fill(keyColor(midi: midi, isBlack: true))
                            .frame(width: blackWidth, height: height * 0.62)
                            .shadow(color: .black.opacity(0.35), radius: 2, x: 0, y: 2)
                    }
                    .buttonStyle(.plain)
                    .offset(x: CGFloat(whitesBefore) * whiteWidth - blackWidth / 2, y: 0)
                    .accessibilityLabel(NoteNames.name(midi: midi))
                }
            }
        }
        .frame(height: 170)
        .environment(\.layoutDirection, .leftToRight)
    }

    private func keyColor(midi: Int, isBlack: Bool) -> Color {
        if liveMidi == midi {
            return .orange
        }
        if playingMidi == midi {
            return .green
        }
        return isBlack ? Color(white: 0.12) : .white
    }
}
