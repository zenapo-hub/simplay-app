import SwiftUI

/// Simplay brand colors, taken from Zvika's home-screen artwork.
enum Brand {
    static let cream = Color(red: 0.98, green: 0.93, blue: 0.85)
    static let orange = Color(red: 0.94, green: 0.42, blue: 0.16)
    static let ink = Color(red: 0.13, green: 0.12, blue: 0.12)
    static let teal = Color(red: 0.13, green: 0.42, blue: 0.45)
}

/// An action the home screen asks the editor to perform on entry.
enum EditorAction {
    case record
    case demo
    case saved
}

/// Simplay home screen: Zvika's artwork on top, then two entries
/// into two completely separate worlds — hum a melody, and guitar
/// chords. Each world keeps its own state; there is no connection
/// between them. The navigation back button returns here.
struct HomeView: View {
    @StateObject private var viewModel = AppViewModel()
    @StateObject private var chordsViewModel = ChordsViewModel()

    var body: some View {
        NavigationStack {
            GeometryReader { geometry in
                ScrollView {
                    VStack(spacing: 13) {
                        heroImage(size: heroSize(for: geometry.size))
                        tagline
                        entryButtons
                        Text("Simplay · play it simple · v\(appVersion) 🎵")
                            .font(.subheadline)
                            .foregroundColor(Brand.ink.opacity(0.55))
                            .padding(.bottom, 4)
                    }
                    .padding(.horizontal, 20)
                    .padding(.top, 6)
                    .padding(.bottom, 4)
                }
            }
            .background(Brand.cream.ignoresSafeArea())
            .navigationBarHidden(true)
        }
        .tint(Brand.orange)
    }

    /// The artwork is square. It is shown whole — never
    /// cropped — at exactly the width of the buttons below
    /// it: screen width minus the 20pt horizontal padding on
    /// each side (353pt on a 393×852 iPhone), so its height
    /// is also 353pt. Spacing and card heights below use the
    /// spare room at the bottom so the entries breathe, while
    /// everything still fits without scrolling on a typical
    /// iPhone; scrolling remains as a fallback for small
    /// devices and large accessibility text.
    private func heroSize(for screenSize: CGSize) -> CGFloat {
        max(0, screenSize.width - 40)
    }

    private func heroImage(size: CGFloat) -> some View {
        Image("SimplayHome")
            .resizable()
            .scaledToFit()
            .frame(width: size, height: size)
            .frame(maxWidth: .infinity)
            .shadow(color: Brand.ink.opacity(0.18), radius: 10, y: 4)
            .accessibilityLabel("Simplay — a warm music room with a piano, guitars, drums and a sleeping dog")
    }

    private var tagline: some View {
        VStack(spacing: 4) {
            // "Let's start playing…" with the ellipsis in brand orange,
            // echoing the Simplay logo in the artwork above.
            (Text("Let’s start playing")
                .foregroundColor(Brand.ink)
             + Text("…")
                .foregroundColor(Brand.orange))
                .font(.title2.bold())
                .lineLimit(1)
                .minimumScaleFactor(0.8)
            Text("Hum a melody for piano & band — or import a song for guitar chords. Two separate worlds; pick one.")
                .font(.footnote)
                .foregroundColor(Brand.ink.opacity(0.65))
                .multilineTextAlignment(.center)
        }
    }

    /// Marketing version from the bundle, so the footer label
    /// updates itself every release.
    private var appVersion: String {
        Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "5.2.0"
    }

    private var entryButtons: some View {
        VStack(spacing: 11) {
            // World 1: hum a melody.
            NavigationLink {
                ContentView(viewModel: viewModel, initialAction: .record)
            } label: {
                entryLabel(emoji: "🎤", title: "Hum a Melody",
                           subtitle: "Hum or whistle → piano & band",
                           background: Brand.orange, foreground: .white)
            }
            .buttonStyle(.plain)

            Divider()
                .padding(.vertical, 0)

            HStack(spacing: 12) {
                NavigationLink {
                    ContentView(viewModel: viewModel, initialAction: .demo)
                } label: {
                    entryCard(emoji: "🎹", title: "Demo Melody",
                              subtitle: "Hear the band right away")
                }
                .buttonStyle(.plain)

                NavigationLink {
                    ContentView(viewModel: viewModel, initialAction: .saved)
                } label: {
                    entryCard(emoji: "💾", title: "My Melodies",
                              subtitle: savedSubtitle)
                }
                .buttonStyle(.plain)
            }

            Divider()
                .padding(.vertical, 0)

            // World 2: guitar chords — completely separate from humming.
            NavigationLink {
                ChordsView(viewModel: chordsViewModel)
            } label: {
                entryLabel(emoji: "🎸", title: "Guitar Chords",
                           subtitle: "Import a song → chords in an easy key",
                           background: Brand.ink, foreground: .white)
            }
            .buttonStyle(.plain)
        }
    }

    private var savedSubtitle: String {
        viewModel.savedMelodies.isEmpty
            ? "Nothing saved yet"
            : "\(viewModel.savedMelodies.count) saved melodies"
    }

    /// Half-width card: vertical layout and fixed height, so both
    /// cards are exactly the same size and text never breaks mid-word.
    private func entryCard(emoji: String, title: String, subtitle: String) -> some View {
        VStack(spacing: 4) {
            Text(emoji)
                .font(.system(size: 26))
            Text(title)
                .font(.headline)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
            Text(subtitle)
                .font(.caption)
                .opacity(0.65)
                .lineLimit(2)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
        }
        .foregroundColor(Brand.ink)
        .frame(maxWidth: .infinity)
        .frame(height: 94)
        .padding(.horizontal, 10)
        .background(Color.white)
        .clipShape(RoundedRectangle(cornerRadius: 20))
        .shadow(color: Brand.ink.opacity(0.12), radius: 6, y: 3)
    }

    private func entryLabel(emoji: String, title: String, subtitle: String,
                            background: Color, foreground: Color) -> some View {
        HStack(spacing: 14) {
            Text(emoji)
                .font(.system(size: 28))
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.headline)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
                Text(subtitle)
                    .font(.caption)
                    .opacity(0.75)
                    .lineLimit(1)
                    .minimumScaleFactor(0.85)
                    .multilineTextAlignment(.leading)
            }
            Spacer()
            Image(systemName: "chevron.right")
                .font(.subheadline.bold())
                .opacity(0.6)
        }
        .foregroundColor(foreground)
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 18)
        .padding(.vertical, 12)
        .background(background)
        .clipShape(RoundedRectangle(cornerRadius: 20))
        .shadow(color: Brand.ink.opacity(0.12), radius: 6, y: 3)
    }
}

#Preview {
    HomeView()
        .environment(\.layoutDirection, .leftToRight)
}
