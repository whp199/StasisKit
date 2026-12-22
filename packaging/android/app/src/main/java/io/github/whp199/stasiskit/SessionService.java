// SPDX-License-Identifier: AGPL-3.0-or-later
package io.github.whp199.stasiskit;

import android.annotation.SuppressLint;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.BroadcastReceiver;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.ServiceConnection;
import android.content.pm.ServiceInfo;
import android.graphics.drawable.Icon;
import android.media.AudioAttributes;
import android.media.AudioFocusRequest;
import android.media.AudioManager;
import android.media.MediaMetadata;
import android.media.session.MediaSession;
import android.media.session.PlaybackState;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;
import android.text.format.DateFormat;

import com.chaquo.python.PyObject;
import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;

import org.json.JSONObject;

import java.util.Date;

/**
 * One StasisKit session: runs the Python app thread and keeps the phone's CPU, the sound process and the sleep
 * timer going while the screen is off, with playback controls on the lock screen.
 */
public class SessionService extends Service implements Session.Listener {
    private static final String CHANNEL = "session";
    private static final String PLAY = "play", PAUSE = "pause", STOP = "stop";

    private MediaSession media;
    private PowerManager.WakeLock wake;
    private AudioManager audio;
    private AudioFocusRequest focus;
    private boolean hasFocus, userPaused, focusPaused, bound, shown, ended;
    private String title = "StasisKit", lastShown = "";
    private long timerEnd;

    private final ServiceConnection connection = new ServiceConnection() {
        @Override
        public void onServiceConnected(ComponentName name, IBinder service) {
        }

        @Override
        public void onServiceDisconnected(ComponentName name) {
            // Android starts the sound process again by itself, and it reconnects to the app
        }
    };

    private final BroadcastReceiver noisy = new BroadcastReceiver() {
        @Override
        public void onReceive(Context context, Intent intent) {
            setUserPaused(true);               // headphones were unplugged: do not wake the room
        }
    };

    @Override
    public void onCreate() {
        super.onCreate();
        audio = getSystemService(AudioManager.class);
        getSystemService(NotificationManager.class).createNotificationChannel(
                new NotificationChannel(CHANNEL, "Sound and sleep timer", NotificationManager.IMPORTANCE_LOW));

        media = new MediaSession(this, "StasisKit");
        media.setCallback(new MediaSession.Callback() {
            @Override
            public void onPlay() {
                setUserPaused(false);
            }

            @Override
            public void onPause() {
                setUserPaused(true);
            }

            @Override
            public void onStop() {
                Session.I.send("quit");
            }
        });
        media.setActive(true);
        show();

        wake = getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "stasiskit:session");
        wake.setReferenceCounted(false);
        wake.acquire();

        focus = new AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
                .setAudioAttributes(new AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC).build())
                .setOnAudioFocusChangeListener(this::onFocus).build();
        takeFocus();

        IntentFilter f = new IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY);
        if (Build.VERSION.SDK_INT >= 33) registerReceiver(noisy, f, Context.RECEIVER_NOT_EXPORTED);
        else registerReceiver(noisy, f);

        Session.I.onAudioWanted = () -> {
            if (!bound) bound = bindService(new Intent(this, AudioService.class), connection,
                    BIND_AUTO_CREATE | BIND_IMPORTANT | BIND_ABOVE_CLIENT);
        };
        Session.I.begin(this);
        Thread t = new Thread(this::runPython, "stasiskit");
        t.start();
    }

    private void runPython() {
        String error;
        try {
            if (!Python.isStarted()) Python.start(new AndroidPlatform(getApplicationContext()));
            PyObject r = Python.getInstance().getModule("stasiskit_android").callAttr("run", Session.I,
                    getFilesDir().getPath(), getCacheDir().getPath());
            error = r == null ? null : r.toString();
        } catch (Throwable e) {
            error = android.util.Log.getStackTraceString(e);
        }
        Session.I.finished(error);
    }

    // ---- sound focus: other apps, calls and alarms ----

    private void takeFocus() {
        hasFocus = audio.requestAudioFocus(focus) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED;
    }

    private void onFocus(int change) {
        if (change == AudioManager.AUDIOFOCUS_GAIN) {
            hasFocus = true;
            focusPaused = false;
        } else if (change == AudioManager.AUDIOFOCUS_LOSS) {
            hasFocus = false;                  // another player took over: stay quiet until asked
            userPaused = true;
            focusPaused = false;
        } else if (change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT) {
            focusPaused = true;                // a call or an alarm: come back afterwards
        }
        applyPause();
    }

    private void setUserPaused(boolean paused) {
        userPaused = paused;
        if (!paused) {
            focusPaused = false;
            if (!hasFocus) takeFocus();
        }
        applyPause();
    }

    private void applyPause() {
        Session.I.send("pause:" + (userPaused || focusPaused ? 1 : 0));
        show();
    }

    // ---- the notification and lock-screen controls ----

    private PendingIntent action(String name) {
        return PendingIntent.getService(this, name.hashCode(), new Intent(this, SessionService.class).setAction(name),
                PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
    }

    @SuppressLint("NotificationPermission")           // media controls are exempt from that permission
    private void show() {
        boolean paused = userPaused || focusPaused;
        String text = timerEnd > 0 ? "Sleep timer ends at " + DateFormat.getTimeFormat(this).format(new Date(timerEnd))
                : paused ? "Sound paused" : "Playing until you stop it";
        String now = title + "\n" + text + "\n" + paused;
        if (shown && now.equals(lastShown)) return;
        lastShown = now;
        media.setMetadata(new MediaMetadata.Builder().putString(MediaMetadata.METADATA_KEY_TITLE, title)
                .putString(MediaMetadata.METADATA_KEY_ARTIST, text).build());
        media.setPlaybackState(new PlaybackState.Builder()
                .setActions(PlaybackState.ACTION_PLAY | PlaybackState.ACTION_PAUSE | PlaybackState.ACTION_PLAY_PAUSE
                        | PlaybackState.ACTION_STOP)
                .addCustomAction(new PlaybackState.CustomAction.Builder(STOP, "Stop", R.drawable.ic_power).build())
                .setState(paused ? PlaybackState.STATE_PAUSED : PlaybackState.STATE_PLAYING,
                        PlaybackState.PLAYBACK_POSITION_UNKNOWN, paused ? 0f : 1f).build());
        PendingIntent open = PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class)
                .setAction(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER), PendingIntent.FLAG_IMMUTABLE);
        Notification n = new Notification.Builder(this, CHANNEL)
                .setSmallIcon(R.drawable.ic_star)
                .setContentTitle(title).setContentText(text).setContentIntent(open)
                .setOngoing(true).setShowWhen(false)
                .setVisibility(Notification.VISIBILITY_PUBLIC)
                .setCategory(Notification.CATEGORY_TRANSPORT)
                .addAction(new Notification.Action.Builder(
                        Icon.createWithResource(this, paused ? R.drawable.ic_play : R.drawable.ic_pause),
                        paused ? "Play" : "Pause", action(paused ? PLAY : PAUSE)).build())
                .addAction(new Notification.Action.Builder(
                        Icon.createWithResource(this, R.drawable.ic_power), "Stop", action(STOP)).build())
                .setStyle(new Notification.MediaStyle().setMediaSession(media.getSessionToken())
                        .setShowActionsInCompactView(0, 1))
                .build();
        if (shown) {
            getSystemService(NotificationManager.class).notify(1, n);
        } else if (Build.VERSION.SDK_INT >= 29) {
            startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK);
        } else {
            startForeground(1, n);
        }
        shown = true;
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String a = intent == null ? null : intent.getAction();
        if (PLAY.equals(a)) setUserPaused(false);
        else if (PAUSE.equals(a)) setUserPaused(true);
        else if (STOP.equals(a)) Session.I.send("quit");
        return START_NOT_STICKY;
    }

    @Override
    public void onState(JSONObject s) {
        title = Sheets.names(s.optString("title", "StasisKit"));
        timerEnd = s.optLong("timerEnd");
        show();
    }

    @Override
    public void onEnded(String error) {
        ended = true;
        stopForeground(STOP_FOREGROUND_REMOVE);
        stopSelf();
    }

    @Override
    public void onTaskRemoved(Intent rootIntent) {
        Session.I.send("quit");                // swiped away from the recent apps
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    @Override
    public void onDestroy() {
        super.onDestroy();
        Session.I.onAudioWanted = null;
        if (!ended) Session.I.send("quit");    // Android ended the service itself
        if (bound) unbindService(connection);
        unregisterReceiver(noisy);
        audio.abandonAudioFocusRequest(focus);
        media.release();
        wake.release();
    }
}
