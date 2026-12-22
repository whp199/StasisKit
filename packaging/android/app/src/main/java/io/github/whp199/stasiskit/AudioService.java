// SPDX-License-Identifier: AGPL-3.0-or-later
package io.github.whp199.stasiskit;

import android.app.Service;
import android.content.Intent;
import android.os.Binder;
import android.os.IBinder;
import android.os.Process;

import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;

/** The sound engine. Runs in the ":audio" process and lives exactly as long as SessionService is bound to it. */
public class AudioService extends Service {
    private final IBinder binder = new Binder();

    @Override
    public void onCreate() {
        super.onCreate();
        Thread t = new Thread(() -> {
            Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO);
            if (!Python.isStarted()) Python.start(new AndroidPlatform(this));
            Python.getInstance().getModule("stasiskit_android").callAttr("audio_service",
                    getFilesDir().getPath(), getCacheDir().getPath());
        }, "stasiskit-audio");
        t.setDaemon(true);
        t.start();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return binder;
    }

    @Override
    public void onDestroy() {
        super.onDestroy();
        Process.killProcess(Process.myPid());  // nothing else runs here, and the synthesis thread never returns
    }
}
