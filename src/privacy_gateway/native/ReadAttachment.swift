import Foundation
import ImageIO
import PDFKit
import Vision

let maxBytes = 2 * 1024 * 1024
let maxCharacters = 40_000

func fail(_ status: Int32) -> Never {
    exit(status)
}

func recognize(_ data: Data, _ format: String) -> String {
    guard let source = CGImageSourceCreateWithData(data as CFData, nil),
          CGImageSourceGetCount(source) == 1,
          CGImageSourceGetType(source) as String? == (format == "png" ? "public.png" : "public.jpeg"),
          let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
          let width = props[kCGImagePropertyPixelWidth] as? Int,
          let height = props[kCGImagePropertyPixelHeight] as? Int,
          width > 0, height > 0, width <= 8192, height <= 8192, width * height <= 12_000_000
    else { fail(2) }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    do {
        let languages = try request.supportedRecognitionLanguages()
        request.recognitionLanguages = ["ru-RU", "en-US"].filter { languages.contains($0) }
        guard !request.recognitionLanguages.isEmpty else { fail(4) }
        let orientation = CGImagePropertyOrientation(rawValue: (props[kCGImagePropertyOrientation] as? NSNumber)?.uint32Value ?? 1) ?? .up
        try VNImageRequestHandler(data: data, orientation: orientation).perform([request])
    } catch { fail(4) }
    return (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n")
}

guard CommandLine.arguments.count == 2 else { fail(2) }
let format = CommandLine.arguments[1]
let data = FileHandle.standardInput.readData(ofLength: maxBytes + 1)
guard !data.isEmpty, data.count <= maxBytes else { fail(2) }
let text: String
switch format {
case "pdf":
    guard let document = PDFDocument(data: data), !document.isEncrypted,
          document.pageCount > 0, document.pageCount <= 12 else { fail(2) }
    var pages = [String]()
    var count = 0
    for index in 0..<document.pageCount {
        guard let page = document.page(at: index), let value = page.string,
              !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { fail(3) }
        count += value.utf8.count
        guard count <= maxCharacters * 4 else { fail(2) }
        pages.append(value)
    }
    text = pages.joined(separator: "\n\n")
case "png", "jpeg":
    text = recognize(data, format)
default:
    fail(2)
}
guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { fail(3) }
guard text.unicodeScalars.count <= maxCharacters else { fail(2) }
FileHandle.standardOutput.write(Data(text.utf8))
