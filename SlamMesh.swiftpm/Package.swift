// swift-tools-version: 5.9

// SlamMesh — monocular SLAM mesh mapper for iPhone (no LiDAR needed).
// Open this .swiftpm folder in Xcode (on the Mac) and run it on your iPhone.

import PackageDescription
import AppleProductTypes

let package = Package(
    name: "SlamMesh",
    platforms: [
        .iOS("17.0")
    ],
    products: [
        .iOSApplication(
            name: "SlamMesh",
            targets: ["AppModule"],
            bundleIdentifier: "com.jonathanstgeorges.slammesh",
            teamIdentifier: "",
            displayVersion: "1.0",
            bundleVersion: "1",
            appIcon: .placeholder(icon: .camera),
            accentColor: .presetColor(.cyan),
            supportedDeviceFamilies: [
                .phone
            ],
            supportedInterfaceOrientations: [
                .portrait
            ],
            capabilities: [
                .camera(purposeString: "SlamMesh uses the camera to track your phone and build a 3D mesh of what you scan.")
            ]
        )
    ],
    targets: [
        .executableTarget(
            name: "AppModule",
            path: "."
        )
    ]
)
