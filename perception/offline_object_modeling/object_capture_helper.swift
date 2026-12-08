import Foundation
import RealityKit
import Darwin

private enum HelperError: Error, CustomStringConvertible {
    case usage
    case unsupported
    case requestFailed(String)
    case missingResult(String)

    var description: String {
        switch self {
        case .usage:
            return "usage: object_capture_helper INPUT_DIR OUTPUT_DIR POSES_JSON POINTS_PLY DETAIL SAMPLE_ORDERING FEATURE_SENSITIVITY OBJECT_MASKING"
        case .unsupported:
            return "RealityKit PhotogrammetrySession is not supported on this Mac"
        case .requestFailed(let message):
            return message
        case .missingResult(let name):
            return "Object Capture did not produce \(name)"
        }
    }
}

private func matrixRows(_ matrix: simd_float4x4) -> [[Float]] {
    (0..<4).map { row in
        (0..<4).map { column in matrix[column][row] }
    }
}

private func matrixRows(_ matrix: simd_float3x3) -> [[Float]] {
    (0..<3).map { row in
        (0..<3).map { column in matrix[column][row] }
    }
}

private func detail(named name: String) -> PhotogrammetrySession.Request.Detail {
    switch name.lowercased() {
    case "preview": return .preview
    case "reduced": return .reduced
    case "medium": return .medium
    case "raw": return .raw
    default: return .full
    }
}

private func writeJSON(
    _ poses: PhotogrammetrySession.Poses,
    to url: URL
) throws {
    var records: [[String: Any]] = []
    for sampleID in poses.posesBySample.keys.sorted() {
        guard let pose = poses.posesBySample[sampleID] else { continue }
        let imageName = poses.urlsBySample[sampleID]?.lastPathComponent
            ?? "sample_\(sampleID)"
        var record: [String: Any] = [
            "sample_id": sampleID,
            "image_name": imageName,
            "camera_pose": matrixRows(pose.transform.matrix),
        ]
        if let intrinsics = pose.intrinsics {
            record["intrinsics"] = matrixRows(intrinsics)
        }
        records.append(record)
    }
    let payload: [String: Any] = ["poses": records]
    let data = try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: url, options: .atomic)
}

private func writePLY(_ pointCloud: PhotogrammetrySession.PointCloud, to url: URL) throws {
    var text = "ply\n"
    text += "format ascii 1.0\n"
    text += "comment RealityKit Object Capture sparse point cloud\n"
    text += "element vertex \(pointCloud.points.count)\n"
    text += "property float x\nproperty float y\nproperty float z\n"
    text += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    text += "end_header\n"
    for point in pointCloud.points {
        text += "\(point.position.x) \(point.position.y) \(point.position.z) "
        text += "\(point.color.x) \(point.color.y) \(point.color.z)\n"
    }
    try text.write(to: url, atomically: true, encoding: .utf8)
}

@main
struct ObjectCaptureHelper {
    static func main() async {
        do {
            try await run()
        } catch {
            FileHandle.standardError.write(Data("ERROR: \(error)\n".utf8))
            Darwin.exit(1)
        }
    }

    private static func run() async throws {
        let arguments = CommandLine.arguments
        guard arguments.count == 9 else { throw HelperError.usage }
        guard PhotogrammetrySession.isSupported else { throw HelperError.unsupported }

        let inputURL = URL(fileURLWithPath: arguments[1], isDirectory: true)
        let modelDirectoryURL = URL(fileURLWithPath: arguments[2], isDirectory: true)
        let posesURL = URL(fileURLWithPath: arguments[3])
        let pointsURL = URL(fileURLWithPath: arguments[4])
        let requestedDetail = detail(named: arguments[5])
        let sampleOrdering = arguments[6].lowercased()
        let featureSensitivity = arguments[7].lowercased()
        let objectMasking = arguments[8].lowercased()

        try FileManager.default.createDirectory(at: modelDirectoryURL, withIntermediateDirectories: true)
        var configuration = PhotogrammetrySession.Configuration()
        configuration.sampleOrdering = sampleOrdering == "sequential" ? .sequential : .unordered
        configuration.featureSensitivity = featureSensitivity == "high" ? .high : .normal
        configuration.isObjectMaskingEnabled = objectMasking == "on"
        let session = try PhotogrammetrySession(input: inputURL, configuration: configuration)

        var wrotePoses = false
        var wrotePoints = false
        var completedModel = false
        var requestErrors: [String] = []

        try session.process(requests: [
            .modelFile(url: modelDirectoryURL, detail: requestedDetail, geometry: nil),
            .poses,
            .pointCloud,
        ])

        for try await output in session.outputs {
            switch output {
            case .requestProgress(_, let fraction):
                print(String(format: "Object Capture progress: %.1f%%", fraction * 100.0))
            case .requestComplete(_, let result):
                switch result {
                case .modelFile(let url):
                    completedModel = true
                    print("Object Capture model: \(url.path)")
                case .poses(let poses):
                    try writeJSON(poses, to: posesURL)
                    wrotePoses = true
                case .pointCloud(let points):
                    try writePLY(points, to: pointsURL)
                    wrotePoints = true
                default:
                    break
                }
            case .requestError(let request, let error):
                requestErrors.append("\(request): \(error.localizedDescription)")
            case .invalidSample(let id, let reason):
                print("Object Capture rejected sample \(id): \(reason)")
            case .skippedSample(let id):
                print("Object Capture skipped sample \(id)")
            case .stitchingIncomplete:
                print("WARNING: Object Capture reported incomplete stitching")
            case .processingComplete:
                if !requestErrors.isEmpty {
                    throw HelperError.requestFailed(requestErrors.joined(separator: "; "))
                }
                guard completedModel else { throw HelperError.missingResult("a model") }
                guard wrotePoses else { throw HelperError.missingResult("camera poses") }
                guard wrotePoints else { throw HelperError.missingResult("a sparse point cloud") }
                return
            case .processingCancelled:
                throw HelperError.requestFailed("Object Capture was cancelled")
            default:
                break
            }
        }
        throw HelperError.requestFailed("Object Capture ended before processingComplete")
    }
}
