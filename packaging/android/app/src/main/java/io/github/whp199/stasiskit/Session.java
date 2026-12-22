// SPDX-License-Identifier: AGPL-3.0-or-later
package io.github.whp199.stasiskit;

import android.os.Handler;
import android.os.Looper;

import org.json.JSONException;
import org.json.JSONObject;

import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;

/**
 * Where the Python app thread and the Android side meet. Python polls the command queue and hands over frames
 * and state; Android never calls into Python while a session runs, so touch never waits for a frame.
 */
public final class Session {
    static final Session I = new Session();

    interface Listener {
        void onState(JSONObject state);

        void onEnded(String error);
    }

    /** All glyphs rasterized so far: count masks of cw x ch bytes. */
    static final class Atlas {
        final byte[] masks;
        final int count, cw, ch;

        Atlas(byte[] masks, int count, int cw, int ch) {
            this.masks = masks;
            this.count = count;
            this.cw = cw;
            this.ch = ch;
        }
    }

    /** Two RGBA layers of cols x rows cells: foreground + low glyph byte, background + high glyph byte. */
    static final class Frame {
        final byte[] cells;
        final int cols, rows;
        final Atlas atlas;

        Frame(byte[] cells, int cols, int rows, Atlas atlas) {
            this.cells = cells;
            this.cols = cols;
            this.rows = rows;
            this.atlas = atlas;
        }
    }

    private final Handler main = new Handler(Looper.getMainLooper());
    private final LinkedBlockingQueue<String> commands = new LinkedBlockingQueue<>();
    private Atlas atlas;                       // only touched by the Python thread
    volatile Frame frame;
    volatile Runnable onFrame;
    volatile Runnable onAudioWanted;

    // main thread only
    private Listener activity, service;
    JSONObject state;
    boolean running;
    String error;                              // of the last session, until the activity has shown it

    void send(String command) {
        commands.add(command);
    }

    void setActivity(Listener l) {
        activity = l;
    }

    void begin(Listener serviceListener) {
        service = serviceListener;
        running = true;
    }

    /** Before a new session is started: forget everything about the last one. */
    void reset() {
        commands.clear();
        running = true;
        error = null;
        state = null;
        frame = null;
    }

    /** The Python thread is done. */
    void finished(String err) {
        main.post(() -> {
            running = false;
            error = err;
            frame = null;
            if (service != null) service.onEnded(err);
            service = null;
            if (activity != null) activity.onEnded(err);
        });
    }

    // ---- called from Python ----

    public String poll(int ms) throws InterruptedException {
        return ms <= 0 ? commands.poll() : commands.poll(ms, TimeUnit.MILLISECONDS);
    }

    public void atlas(byte[] masks, int count, int cw, int ch) {
        atlas = new Atlas(masks, count, cw, ch);
    }

    public void frame(byte[] cells, int cols, int rows) {
        frame = new Frame(cells, cols, rows, atlas);
        Runnable r = onFrame;
        if (r != null) r.run();
    }

    public void state(String json) {
        main.post(() -> {
            try {
                state = new JSONObject(json);
            } catch (JSONException e) {
                return;
            }
            if (service != null) service.onState(state);
            if (activity != null) activity.onState(state);
        });
    }

    public void startAudio() {
        Runnable r = onAudioWanted;
        if (r != null) main.post(r);
    }
}
