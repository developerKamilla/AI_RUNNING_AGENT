import AppKit
import PDFKit
import Vision

guard CommandLine.arguments.count == 3,
      let document = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[1])),
      let requested = Int(CommandLine.arguments[2]) else { exit(2) }

let range = requested == 0 ? Array(0..<document.pageCount) : [requested - 1]
var texts: [String] = []
for index in range {
    guard let page = document.page(at: index) else { exit(2) }
    let image = page.thumbnail(of: NSSize(width: 1500, height: 2100), for: .mediaBox)
    guard let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        texts.append("")
        continue
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLanguages = ["ru-RU", "en-US"]
    request.recognitionLevel = .accurate
    try VNImageRequestHandler(cgImage: cgImage).perform([request])
    texts.append((request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " "))
}
FileHandle.standardOutput.write(try JSONEncoder().encode(texts))
