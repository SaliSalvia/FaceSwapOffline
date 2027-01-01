plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.faceswap.offline"
    compileSdk = 34
    // Must match the NDK the CI installs (see .github/workflows/build.yml).
    ndkVersion = "26.1.10909125"

    defaultConfig {
        applicationId = "com.faceswap.offline"
        minSdk = 26
        targetSdk = 34
        versionCode = 2
        versionName = "1.0.2"
        ndk {
            // Helio G100-Ultra (Redmi Note 14 Pro 4G) is arm64; keep the APK slim.
            abiFilters += listOf("arm64-v8a")
        }
    }

    signingConfigs {
        create("release") {
            // CI injects the personal key via env vars (decoded from repo secrets).
            val ksFile = System.getenv("KS_FILE")
            if (ksFile != null) {
                storeFile = file(ksFile)
                storeType = "PKCS12"
                storePassword = System.getenv("KS_PASS")
                keyAlias = System.getenv("KS_ALIAS")
                keyPassword = System.getenv("KS_KEYPASS")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            isShrinkResources = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            // Personal key when secrets are configured; debug-signed fallback otherwise
            // (still installable, so the pipeline never dead-ends).
            signingConfig = if (System.getenv("KS_FILE") != null) {
                signingConfigs.getByName("release")
            } else {
                signingConfigs.getByName("debug")
            }
        }
    }

    lint {
        // Never break the CI release build on lint findings.
        checkReleaseBuilds = false
        abortOnError = false
    }

    androidResources {
        // ORT mmaps model bytes straight from the APK when uncompressed.
        noCompress += listOf("onnx", "raw")
    }

    buildFeatures {
        compose = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }
}

dependencies {
    // ONNX Runtime mobile (includes CPU/MLAS + XNNPACK EP, arm64-v8a .so inside the AAR)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.18.0")

    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.activity:activity-compose:1.9.0")
    implementation("androidx.compose.ui:ui:1.6.8")
    implementation("androidx.compose.ui:ui-tooling-preview:1.6.8")
    implementation("androidx.compose.material3:material3:1.2.1")
    implementation("androidx.compose.material:material-icons-extended:1.6.8")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.3")
    implementation("androidx.work:work-runtime-ktx:2.9.0")
    implementation("androidx.datastore:datastore-preferences:1.1.1")
    implementation("androidx.exifinterface:exifinterface:1.3.7")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
    implementation("io.coil-kt:coil-compose:2.6.0")

    testImplementation(kotlin("test"))
    testImplementation("org.json:json:20240303")
}
