// SPDX-License-Identifier: AGPL-3.0-or-later
package io.github.whp199.stasiskit;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.ApplicationInfo;
import android.content.res.Configuration;
import android.graphics.Insets;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.content.res.ColorStateList;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.DisplayCutout;
import android.view.GestureDetector;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.window.OnBackInvokedCallback;
import android.window.OnBackInvokedDispatcher;

import org.json.JSONObject;

/** The screen: the picture, touch gestures, and controls that appear on a tap and hide again by themselves. */
public class MainActivity extends Activity implements Session.Listener {
    private static final long CONTROLS_MS = 7000;
    private static final int MATCH = ViewGroup.LayoutParams.MATCH_PARENT, WRAP = ViewGroup.LayoutParams.WRAP_CONTENT;

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable hideControls = () -> showControls(false);
    private Sheets ui;
    private GridView grid;
    private FrameLayout root, controls, sheetHost;
    private LinearLayout top, bottom;
    private TextView title, variant, hint, starting;
    private OnBackInvokedCallback back;
    private boolean started, introduced, debugged;
    private JSONObject state;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        ui = new Sheets(this);
        if (Build.VERSION.SDK_INT >= 28) {
            WindowManager.LayoutParams p = getWindow().getAttributes();
            p.layoutInDisplayCutoutMode = Build.VERSION.SDK_INT >= 30
                    ? WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
                    : WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
            getWindow().setAttributes(p);
        }
        root = new FrameLayout(this);
        root.setBackgroundColor(0xFF000000);
        grid = new GridView(this);
        Session.I.onFrame = grid::requestRender;
        root.addView(grid, new FrameLayout.LayoutParams(MATCH, MATCH));
        starting = ui.text("Preparing your pod…", 18, 0xFF9AA5B8);
        root.addView(starting, new FrameLayout.LayoutParams(WRAP, WRAP, Gravity.CENTER));
        buildControls();
        sheetHost = new FrameLayout(this);
        sheetHost.setBackgroundColor(0x66000000);
        sheetHost.setVisibility(View.GONE);
        sheetHost.setOnClickListener(v -> closeSheet());
        sheetHost.setContentDescription("Close");
        root.addView(sheetHost, new FrameLayout.LayoutParams(MATCH, MATCH));
        setContentView(root);
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            applyInsets(insets);
            return insets;
        });
        listenForTouches();
        immersive();
    }

    // ---- layout ----

    private View button(int icon, String label, Runnable tap) {
        LinearLayout b = new LinearLayout(this);
        b.setOrientation(LinearLayout.VERTICAL);
        b.setGravity(Gravity.CENTER);
        b.setMinimumHeight(ui.px(64));
        b.setBackground(new RippleDrawable(ColorStateList.valueOf(0x40FFFFFF), null, ui.round(0xFFFFFFFF, 16)));
        ImageView i = new ImageView(this);
        i.setImageResource(icon);
        i.setColorFilter(0xFFE6EBF3);
        b.addView(i, new LinearLayout.LayoutParams(ui.px(28), ui.px(28)));
        if (label != null) {
            TextView t = ui.text(label, 13, 0xFFE6EBF3);
            t.setMaxLines(1);
            b.addView(t, new LinearLayout.LayoutParams(WRAP, WRAP));
        }
        b.setOnClickListener(v -> tap.run());
        return b;
    }

    private void buildControls() {
        controls = new FrameLayout(this);
        controls.setVisibility(View.GONE);

        top = new LinearLayout(this);
        top.setGravity(Gravity.CENTER_VERTICAL);
        top.setBackground(new GradientDrawable(GradientDrawable.Orientation.TOP_BOTTOM,
                new int[]{0xF2060A12, 0xCC060A12, 0x00060A12}));
        LinearLayout names = new LinearLayout(this);
        names.setOrientation(LinearLayout.VERTICAL);
        title = ui.text("", 22, 0xFFFFFFFF);
        variant = ui.text("", 15, 0xFFB6C0D0);
        names.addView(title);
        names.addView(variant);
        top.addView(names, new LinearLayout.LayoutParams(0, WRAP, 1));
        View stop = button(R.drawable.ic_power, "Stop", () -> Session.I.send("quit"));
        stop.setContentDescription("Stop StasisKit");
        top.addView(stop, new LinearLayout.LayoutParams(ui.px(64), WRAP));
        controls.addView(top, new FrameLayout.LayoutParams(MATCH, WRAP, Gravity.TOP));

        View prev = button(R.drawable.ic_prev, null, () -> key("left"));
        prev.setContentDescription("Previous view");
        View next = button(R.drawable.ic_next, null, () -> key("right"));
        next.setContentDescription("Next view");
        for (View v : new View[]{prev, next}) {
            v.setBackground(new RippleDrawable(ColorStateList.valueOf(0x40FFFFFF), ui.round(0x99060A12, 32), null));
            FrameLayout.LayoutParams p = new FrameLayout.LayoutParams(ui.px(56), ui.px(64),
                    Gravity.CENTER_VERTICAL | (v == prev ? Gravity.START : Gravity.END));
            p.setMargins(ui.px(8), 0, ui.px(8), 0);
            controls.addView(v, p);
        }

        LinearLayout foot = new LinearLayout(this);
        foot.setOrientation(LinearLayout.VERTICAL);
        foot.setGravity(Gravity.CENTER_HORIZONTAL);
        hint = ui.text("Swipe sideways for another view, or up for another look", 14, 0xFFE6EBF3);
        hint.setGravity(Gravity.CENTER);
        hint.setPadding(ui.px(14), ui.px(8), ui.px(14), ui.px(8));
        hint.setBackground(ui.round(0xE6060A12, 16));
        LinearLayout.LayoutParams hp = new LinearLayout.LayoutParams(WRAP, WRAP);
        hp.bottomMargin = ui.px(10);
        foot.addView(hint, hp);
        bottom = new LinearLayout(this);
        bottom.setGravity(Gravity.CENTER);
        bottom.setBackground(new GradientDrawable(GradientDrawable.Orientation.BOTTOM_TOP,
                new int[]{0xF2060A12, 0xE6060A12, 0xB3060A12}));
        bottom.addView(button(R.drawable.ic_views, "Views", () -> openSheet("views")), cell());
        bottom.addView(button(R.drawable.ic_sound, "Sound", () -> openSheet("sound")), cell());
        bottom.addView(button(R.drawable.ic_timer, "Timer", () -> openSheet("timer")), cell());
        bottom.addView(button(R.drawable.ic_breathe, "Breathe", () -> {
            key("b");
            showControls(false);
        }), cell());
        bottom.addView(button(R.drawable.ic_settings, "Settings", () -> openSheet("settings")), cell());
        foot.addView(bottom, new LinearLayout.LayoutParams(MATCH, WRAP));
        controls.addView(foot, new FrameLayout.LayoutParams(MATCH, WRAP, Gravity.BOTTOM));
        root.addView(controls, new FrameLayout.LayoutParams(MATCH, MATCH));
    }

    private LinearLayout.LayoutParams cell() {
        return new LinearLayout.LayoutParams(0, WRAP, 1);
    }

    private void applyInsets(WindowInsets insets) {
        int l = 0, t = 0, r = 0, b = 0, ob = ui.px(16);
        if (Build.VERSION.SDK_INT >= 30) {
            Insets c = insets.getInsets(WindowInsets.Type.displayCutout());
            l = c.left;
            t = c.top;
            r = c.right;
            b = c.bottom;
            ob = Math.max(ob, insets.getInsetsIgnoringVisibility(WindowInsets.Type.systemBars()).bottom);
        } else if (Build.VERSION.SDK_INT >= 28 && insets.getDisplayCutout() != null) {
            DisplayCutout c = insets.getDisplayCutout();
            l = c.getSafeInsetLeft();
            t = c.getSafeInsetTop();
            r = c.getSafeInsetRight();
            b = c.getSafeInsetBottom();
        }
        FrameLayout.LayoutParams g = (FrameLayout.LayoutParams) grid.getLayoutParams();
        if (g.leftMargin != l || g.topMargin != t || g.rightMargin != r || g.bottomMargin != b) {
            g.setMargins(l, t, r, b);          // the picture stays clear of the camera hole
            grid.setLayoutParams(g);
        }
        top.setPadding(l + ui.px(20), t + ui.px(10), r + ui.px(12), ui.px(28));
        bottom.setPadding(l + ui.px(6), ui.px(22), r + ui.px(6), b + ob);
        sheetHost.setPadding(l + ui.px(8), t + ui.px(24), r + ui.px(8), b + ob);
    }

    private void immersive() {
        if (Build.VERSION.SDK_INT >= 30) {
            getWindow().setDecorFitsSystemWindows(false);
            WindowInsetsController c = getWindow().getInsetsController();
            if (c != null) {
                c.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
                c.hide(WindowInsets.Type.systemBars());
            }
        } else {
            getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                    | View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                    | View.SYSTEM_UI_FLAG_LAYOUT_STABLE | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                    | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION);
        }
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) immersive();
    }

    // ---- touch ----

    private static void key(String k) {
        Session.I.send("key:" + k);
    }

    private void tapped() {
        String panel = state == null ? "" : state.optString("panel");
        if (!panel.isEmpty() || (state != null && state.optBoolean("asleep"))) key("tap");
        else showControls(controls.getVisibility() != View.VISIBLE);
    }

    @SuppressLint("ClickableViewAccessibility")       // screen readers use the click listener below
    private void listenForTouches() {
        GestureDetector d = new GestureDetector(this, new GestureDetector.SimpleOnGestureListener() {
            @Override
            public boolean onDown(MotionEvent e) {
                return true;
            }

            @Override
            public boolean onSingleTapUp(MotionEvent e) {
                tapped();
                return true;
            }

            @Override
            public boolean onFling(MotionEvent a, MotionEvent b, float vx, float vy) {
                if (a == null || state == null) return false;
                float dx = b.getX() - a.getX(), dy = b.getY() - a.getY();
                if (Math.max(Math.abs(dx), Math.abs(dy)) < ui.px(48)) return false;
                if (Math.abs(dx) > Math.abs(dy)) key(dx < 0 ? "right" : "left");
                else key(dy < 0 ? "v" : "V");
                return true;
            }
        });
        grid.setOnTouchListener((v, e) -> d.onTouchEvent(e));
        grid.setOnClickListener(v -> tapped());
        grid.setContentDescription("StasisKit. Tap for the controls.");
    }

    private void showControls(boolean show) {
        handler.removeCallbacks(hideControls);
        if (show) {
            controls.setAlpha(0f);
            controls.setVisibility(View.VISIBLE);
            controls.animate().alpha(1f).setDuration(180).withEndAction(null);
            handler.postDelayed(hideControls, CONTROLS_MS);
        } else if (controls.getVisibility() == View.VISIBLE) {
            controls.animate().alpha(0f).setDuration(250).withEndAction(() -> {
                controls.setVisibility(View.GONE);
                hint.setVisibility(View.GONE);
            });
        }
    }

    // ---- sheets ----

    private void openSheet(String which) {
        if (state == null) return;
        View s;
        switch (which) {
            case "views": s = ui.views(state, this::closeSheet); break;
            case "sound": s = ui.sound(state); break;
            case "timer": s = ui.timer(state, this::closeSheet); break;
            default: s = ui.settings(state, this::closeSheet, this::about);
        }
        showControls(false);
        sheetHost.removeAllViews();
        FrameLayout.LayoutParams p = new FrameLayout.LayoutParams(
                Math.min(ui.px(560), getResources().getDisplayMetrics().widthPixels - ui.px(16)), WRAP,
                Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        p.topMargin = getResources().getConfiguration().orientation == Configuration.ORIENTATION_PORTRAIT
                ? getResources().getDisplayMetrics().heightPixels / 4 : 0;      // the picture stays in sight
        sheetHost.addView(s, p);
        sheetHost.setVisibility(View.VISIBLE);
        s.setTranslationY(ui.px(80));
        s.setAlpha(0f);
        s.animate().translationY(0).alpha(1f).setDuration(180);
        if (Build.VERSION.SDK_INT >= 33 && back == null) {
            back = this::closeSheet;
            getOnBackInvokedDispatcher().registerOnBackInvokedCallback(OnBackInvokedDispatcher.PRIORITY_DEFAULT, back);
        }
    }

    private void closeSheet() {
        sheetHost.setVisibility(View.GONE);
        sheetHost.removeAllViews();
        if (Build.VERSION.SDK_INT >= 33 && back != null) {
            getOnBackInvokedDispatcher().unregisterOnBackInvokedCallback(back);
            back = null;
        }
    }

    @SuppressLint("GestureBackNavigation")            // newer versions: see openSheet
    @Override
    public void onBackPressed() {              // Android 12 and older
        if (sheetHost.getVisibility() == View.VISIBLE) closeSheet();
        else moveTaskToBack(true);             // the sound goes on, as with the Home button
    }

    private void about() {
        String version = "";
        try {
            version = getPackageManager().getPackageInfo(getPackageName(), 0).versionName;
        } catch (Exception ignored) {
        }
        new AlertDialog.Builder(this).setTitle("StasisKit " + version)
                .setMessage("Every picture is drawn live and every sound is made live; there are no recordings.\n\n"
                        + "StasisKit is free software under the GNU AGPL, version 3 or later. Its source code is at "
                        + "github.com/whp199/StasisKit.\n\n"
                        + "Only the Arcane Archive uses the internet: it fetches Magic card data and art from "
                        + "Scryfall. It is unofficial Fan Content permitted under the Fan Content Policy. Not "
                        + "approved/endorsed by Wizards. Portions of the materials used are property of Wizards of "
                        + "the Coast. ©Wizards of the Coast LLC.\n\n"
                        + "Built with Python, NumPy, Pillow, Chaquopy and the Hack typeface.")
                .setPositiveButton("Close", null).show();
    }

    // ---- the session ----

    @Override
    public void onState(JSONObject s) {
        String before = state == null ? null : state.optString("panel");
        state = s;
        starting.setVisibility(View.GONE);
        ui.setAccent(s.optString("accent"));
        title.setText(Sheets.names(s.optString("title")));
        variant.setText(Sheets.sentence(s.optString("variantName")));
        if (s.optBoolean("keepOn")) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        if (s.optBoolean("asleep")) {
            closeSheet();
            showControls(false);
        }
        if (!introduced && before != null && s.optString("panel").isEmpty()) {
            introduced = true;                 // the start-up panel has gone: show what there is to touch
            SharedPreferences p = getPreferences(MODE_PRIVATE);
            int starts = p.getInt("starts", 0);
            if (starts < 4) p.edit().putInt("starts", starts + 1).apply();
            hint.setVisibility(starts < 4 ? View.VISIBLE : View.GONE);
            showControls(true);
        }
    }

    @Override
    public void onEnded(String error) {
        state = null;
        if (error == null) {
            finishAndRemoveTask();
            return;
        }
        if (started) showError();              // otherwise when the activity is next opened
    }

    private void showError() {
        String details = Session.I.error;
        Session.I.error = null;
        String report = "StasisKit stopped on " + Build.MANUFACTURER + " " + Build.MODEL + ", Android "
                + Build.VERSION.RELEASE + "\n\n" + details;
        new AlertDialog.Builder(this).setTitle("StasisKit stopped unexpectedly")
                .setMessage("Sorry about that. You can start it again, or send the details to whoever gave you the app.")
                .setCancelable(false)
                .setPositiveButton("Start again", (d, w) -> startSession())
                .setNeutralButton("Send details", (d, w) -> {
                    startActivity(Intent.createChooser(new Intent(Intent.ACTION_SEND).setType("text/plain")
                            .putExtra(Intent.EXTRA_TEXT, report), "Send details"));
                    finishAndRemoveTask();
                })
                .setNegativeButton("Close", (d, w) -> finishAndRemoveTask()).show();
    }

    private void startSession() {
        if (!Session.I.running) {
            state = null;
            introduced = false;
            starting.setVisibility(View.VISIBLE);
            Session.I.reset();
            grid.reportSize();
            startForegroundService(new Intent(this, SessionService.class));
        }
    }

    @Override
    protected void onStart() {
        super.onStart();
        started = true;
        Session.I.setActivity(this);
        if (Session.I.error != null) showError();
        else if (!Session.I.running) startSession();
        else {
            Session.I.send("visible:1");
            if (Session.I.state != null) onState(Session.I.state);
        }
        if (!debugged) debugCommand(getIntent());
        debugged = true;
    }

    @Override
    protected void onResume() {
        super.onResume();
        grid.onResume();
    }

    @Override
    protected void onPause() {
        super.onPause();
        if (!isInMultiWindowMode()) grid.onPause();
    }

    @Override
    protected void onStop() {
        super.onStop();
        started = false;
        Session.I.send("visible:0");
        grid.onPause();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        handler.removeCallbacksAndMessages(null);
        Session.I.setActivity(null);
        Session.I.onFrame = null;
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        debugCommand(intent);
    }

    /** For tests, in debug builds only: adb shell am start ... --es cmd "timer:1" */
    private void debugCommand(Intent intent) {
        String cmd = intent == null ? null : intent.getStringExtra("cmd");
        if (cmd != null && (getApplicationInfo().flags & ApplicationInfo.FLAG_DEBUGGABLE) != 0)
            for (String c : cmd.split(";")) Session.I.send(c);
    }
}
