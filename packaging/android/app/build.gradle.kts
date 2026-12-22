// SPDX-License-Identifier: AGPL-3.0-or-later
import java.util.Properties

plugins {
    id("com.android.application")
    id("com.chaquo.python")
}

val repo = rootDir.parentFile.parentFile                       // the StasisKit checkout
val pkgVersion = Regex("__version__ = \"(\\d+)\\.(\\d+)\\.(\\d+)\"")
    .find(File(repo, "stasiskit/__init__.py").readText())!!.groupValues.drop(1).map { it.toInt() }

// The release key lives outside the repository.  Updates install over each other only when they are signed
// with the same key, so back it up.  Without one, the release APK is left unsigned.
val signingFile = File((findProperty("stasiskit.signing") as String?)
    ?: "${System.getProperty("user.home")}/.config/stasiskit-android/signing.properties")
val signing = Properties().apply { if (signingFile.isFile) signingFile.inputStream().use { load(it) } }

android {
    namespace = "io.github.whp199.stasiskit"
    compileSdk = 36
    buildToolsVersion = "36.0.0"

    defaultConfig {
        applicationId = "io.github.whp199.stasiskit"
        minSdk = 26                                            // AAudio needs Android 8
        targetSdk = 36
        versionCode = pkgVersion[0] * 10000 + pkgVersion[1] * 100 + pkgVersion[2]
        versionName = pkgVersion.joinToString(".")
        // every current phone is arm64; -Pabi=x86_64 is for the emulator
        ndk { abiFilters += ((findProperty("abi") as String?) ?: "arm64-v8a").split(",") }
    }
    signingConfigs {
        if (signing.containsKey("storeFile")) create("release") {
            storeFile = File(signingFile.parentFile, signing.getProperty("storeFile"))
            storePassword = signing.getProperty("storePassword")
            keyAlias = signing.getProperty("keyAlias")
            keyPassword = signing.getProperty("keyPassword")
        }
    }
    buildTypes {
        release {
            isMinifyEnabled = false                            // Python calls the Java side by name
            signingConfig = signingConfigs.findByName("release")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

chaquopy {
    defaultConfig {
        version = "3.13"
        pip {
            install("numpy==1.26.2")
            install("pillow==11.0.0")
        }
    }
    sourceSets.getByName("main") { srcDir(layout.buildDirectory.dir("stasiskit-src").get().asFile) }
}

// The Python package itself, straight from the checkout, with the font that prepare.py found
val syncPackage = tasks.register<Sync>("syncStasisKit") {
    from(File(repo, "stasiskit")) {
        into("stasiskit")
        exclude("**/__pycache__/**", "audio/winmm.py")
    }
    from(File(rootDir, "build/fonts")) { into("stasiskit/fonts") }
    into(layout.buildDirectory.dir("stasiskit-src"))
    doFirst { check(File(rootDir, "build/fonts/Hack-Regular.ttf").isFile) { "run prepare.py first" } }
}
tasks.configureEach { if (name.matches(Regex("merge.*PythonSources"))) dependsOn(syncPackage) }
