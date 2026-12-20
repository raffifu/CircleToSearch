/*
 * Lift: on-device object cutout (MobileSAM through ONNX Runtime).
 *
 * Plain JVM module so the segmentation pipeline can be unit-tested, and checked
 * against the real models, on a desktop JVM in CI. The ONNX Runtime API is
 * compile-only here: the Android app ships onnxruntime-android, which provides
 * the same ai.onnxruntime classes at runtime.
 */
plugins {
    alias(libs.plugins.kotlin.jvm)
}

java {
    sourceCompatibility = JavaVersion.VERSION_11
    targetCompatibility = JavaVersion.VERSION_11
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_11)
    }
}

dependencies {
    compileOnly(libs.onnxruntime.jvm)
    testImplementation(libs.onnxruntime.jvm)
    testImplementation(libs.junit)
}

tasks.test {
    // Folder with the downloaded MobileSAM models; the real-model test is skipped without it.
    systemProperty("lift.modelDir", System.getenv("LIFT_MODEL_DIR") ?: "")
    testLogging {
        events("passed", "skipped", "failed")
        showStandardStreams = true
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
}
