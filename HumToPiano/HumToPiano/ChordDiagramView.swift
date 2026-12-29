import SwiftUI

/// Guitar fingering diagram: six vertical strings (lowest on
/// the left, as in chord charts), five frets, finger dots,
/// open-string (○) or muted (✕) markers, a barre bar, and the
/// starting fret number.
struct ChordDiagramView: View {
    var chord: GuitarChord
    var width: CGFloat = 150

    private var fingering: GuitarFingering { chord.fingering }
    private var fretCount: Int { 5 }
    private var height: CGFloat { width * 1.25 }

    var body: some View {
        Canvas { context, size in
            draw(context: context, size: size)
        }
        .frame(width: width, height: height)
        .environment(\.layoutDirection, .leftToRight)
        .accessibilityLabel("Guitar fingering for the \(chord.name) chord")
    }

    private func draw(context: GraphicsContext, size: CGSize) {
        let fingering = self.fingering
        let baseFret = fingering.baseFret
        let leftPad: CGFloat = 22
        let topPad: CGFloat = 26
        let gridWidth = size.width - leftPad - 10
        let gridHeight = size.height - topPad - 8
        let stringGap = gridWidth / 5
        let fretGap = gridHeight / CGFloat(fretCount)
        let ink = Brand.ink
        let lineColor = ink.opacity(0.75)

        func x(forString string: Int) -> CGFloat {
            leftPad + CGFloat(string) * stringGap
        }
        func y(forFretRow row: Int) -> CGFloat {
            topPad + CGFloat(row) * fretGap
        }

        // Starting fret number when not starting at the nut.
        if baseFret > 1 {
            context.draw(
                Text("\(baseFret)").font(.caption.bold()).foregroundColor(ink),
                at: CGPoint(x: leftPad - 12, y: y(forFretRow: 0) + fretGap / 2),
                anchor: .center)
        }

        // Fret lines; the nut (fret 0) is thicker.
        for row in 0...fretCount {
            let isNut = baseFret == 1 && row == 0
            var path = Path()
            path.move(to: CGPoint(x: x(forString: 0), y: y(forFretRow: row)))
            path.addLine(to: CGPoint(x: x(forString: 5), y: y(forFretRow: row)))
            context.stroke(path, with: .color(lineColor),
                           lineWidth: isNut ? 4 : 1.2)
        }
        // Strings.
        for string in 0..<6 {
            var path = Path()
            path.move(to: CGPoint(x: x(forString: string), y: y(forFretRow: 0)))
            path.addLine(to: CGPoint(x: x(forString: string), y: y(forFretRow: fretCount)))
            context.stroke(path, with: .color(lineColor), lineWidth: 1.2)
        }

        // Open / muted string markers above the nut.
        for (string, fret) in fingering.frets.enumerated() {
            let center = CGPoint(x: x(forString: string), y: topPad - 13)
            if fret == 0 {
                let rect = CGRect(x: center.x - 5, y: center.y - 5, width: 10, height: 10)
                context.stroke(Path(ellipseIn: rect), with: .color(ink), lineWidth: 1.6)
            } else if fret < 0 {
                var path = Path()
                path.move(to: CGPoint(x: center.x - 5, y: center.y - 5))
                path.addLine(to: CGPoint(x: center.x + 5, y: center.y + 5))
                path.move(to: CGPoint(x: center.x + 5, y: center.y - 5))
                path.addLine(to: CGPoint(x: center.x - 5, y: center.y + 5))
                context.stroke(path, with: .color(ink), lineWidth: 1.6)
            }
        }

        // Barre bar: a rounded rectangle over the strings pressed
        // at the barre fret.
        if let barre = fingering.barreFret {
            let row = barre - baseFret
            if row >= 0 && row < fretCount {
                let stringsOnBarre = fingering.frets.enumerated()
                    .filter { $0.element == barre }
                    .map { $0.offset }
                if let first = stringsOnBarre.first, let last = stringsOnBarre.last,
                   last > first {
                    let rect = CGRect(
                        x: x(forString: first) - 8,
                        y: y(forFretRow: row) + fretGap / 2 - 8,
                        width: x(forString: last) - x(forString: first) + 16,
                        height: 16)
                    context.fill(Path(roundedRect: rect, cornerRadius: 8),
                                 with: .color(Brand.orange))
                }
            }
        }

        // Finger dots.
        for (string, fret) in fingering.frets.enumerated() where fret > 0 {
            let row = fret - baseFret
            guard row >= 0 && row < fretCount else { continue }
            // A dot on the barre fret is already covered by the bar.
            if fret == fingering.barreFret { continue }
            let center = CGPoint(x: x(forString: string),
                                 y: y(forFretRow: row) + fretGap / 2)
            let rect = CGRect(x: center.x - 8, y: center.y - 8, width: 16, height: 16)
            context.fill(Path(ellipseIn: rect), with: .color(Brand.orange))
        }
    }
}

#Preview {
    HStack {
        ChordDiagramView(chord: GuitarChord(rootPitchClass: 9, quality: .minor))
        ChordDiagramView(chord: GuitarChord(rootPitchClass: 5, quality: .major))
        ChordDiagramView(chord: GuitarChord(rootPitchClass: 6, quality: .minor))
    }
}
