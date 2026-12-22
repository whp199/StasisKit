// SPDX-License-Identifier: AGPL-3.0-or-later
package io.github.whp199.stasiskit;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.os.Build;
import android.text.format.DateFormat;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.Switch;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.Date;
import java.util.Locale;
import java.util.function.Consumer;
import java.util.function.IntConsumer;

/** The panels that slide up from the bottom: views, sound, sleep timer, settings. */
final class Sheets {
    private static final int TEXT = 0xFFE6EBF3, DIM = 0xFF9AA5B8, CHIP = 0xFF1E2636, PANEL = 0xF5101520;
    private static final int[] TIMER_MINUTES = {15, 30, 45, 60, 90, 120, 180, 240, 480};

    private final Activity activity;
    private final float dp;
    private int accent = 0xFF8AB4FF;

    Sheets(Activity activity) {
        this.activity = activity;
        dp = activity.getResources().getDisplayMetrics().density;
    }

    int px(float v) {
        return Math.round(v * dp);
    }

    private static void send(String command) {
        Session.I.send(command);
    }

    void setAccent(String hex) {
        try {
            accent = Color.parseColor(hex);
        } catch (IllegalArgumentException ignored) {
        }
    }

    // ---- building blocks ----

    TextView text(String s, float sp, int color) {
        TextView t = new TextView(activity);
        t.setText(s);
        t.setTextSize(sp);
        t.setTextColor(color);
        return t;
    }

    GradientDrawable round(int color, float radius) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(color);
        d.setCornerRadius(px(radius));
        return d;
    }

    private LinearLayout column() {
        LinearLayout l = new LinearLayout(activity);
        l.setOrientation(LinearLayout.VERTICAL);
        return l;
    }

    private static LinearLayout.LayoutParams wide(int top) {
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        p.topMargin = top;
        return p;
    }

    private void heading(LinearLayout to, String s) {
        TextView t = text(s, 14, DIM);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        if (Build.VERSION.SDK_INT >= 28) t.setAccessibilityHeading(true);
        to.addView(t, wide(px(22)));
    }

    private TextView chip(String label, boolean on, Runnable tap) {
        TextView t = text(label, 16, on ? 0xFF0A0F1A : TEXT);
        t.setGravity(Gravity.CENTER);
        t.setMinHeight(px(48));
        t.setPadding(px(12), px(8), px(12), px(8));
        t.setBackground(new RippleDrawable(ColorStateList.valueOf(0x40FFFFFF), round(on ? accent : CHIP, 14), null));
        t.setSelected(on);
        t.setOnClickListener(v -> tap.run());
        return t;
    }

    /** Chips in rows of `across`, one of them (or none: -1) selected. */
    private void chips(LinearLayout to, int across, String[] labels, int selected, IntConsumer pick) {
        LinearLayout row = null;
        for (int i = 0; i < labels.length; i++) {
            if (i % across == 0) {
                row = new LinearLayout(activity);
                to.addView(row, wide(px(8)));
            }
            int n = i;
            LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1);
            if (i % across > 0) p.leftMargin = px(8);
            row.addView(chip(labels[i], i == selected, () -> pick.accept(n)), p);
        }
        for (int i = labels.length; row != null && i % across != 0; i++) {
            LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(0, 1, 1);
            p.leftMargin = px(8);
            row.addView(new View(activity), p);
        }
    }

    private SeekBar slider(String name, double value, Consumer<Double> moved) {
        SeekBar s = new SeekBar(activity);
        s.setMax(100);
        s.setProgress((int) Math.round(value * 100));
        s.setContentDescription(name);
        s.setMinimumHeight(px(48));
        s.setPadding(px(14), px(14), px(14), px(14));
        s.setProgressTintList(ColorStateList.valueOf(accent));
        s.setThumbTintList(ColorStateList.valueOf(accent));
        s.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar bar, int progress, boolean fromUser) {
                if (fromUser) moved.accept(progress / 100.0);
            }

            @Override
            public void onStartTrackingTouch(SeekBar bar) {
            }

            @Override
            public void onStopTrackingTouch(SeekBar bar) {
            }
        });
        return s;
    }

    private void toggle(LinearLayout to, String label, boolean on, Consumer<Boolean> set) {
        Switch s = new Switch(activity);
        s.setText(label);
        s.setTextSize(16);
        s.setTextColor(TEXT);
        s.setChecked(on);
        s.setMinHeight(px(52));
        s.setOnCheckedChangeListener((b, v) -> set.accept(v));
        to.addView(s, wide(px(8)));
    }

    private View sheet(String title, LinearLayout body) {
        LinearLayout all = column();
        all.setBackground(round(PANEL, 24));
        all.setPadding(px(20), px(18), px(8), px(20));
        body.setPadding(0, 0, px(12), 0);      // room for the scroll bar
        all.setClickable(true);                // taps on the panel do not close it
        TextView t = text(title, 22, TEXT);
        all.addView(t, wide(0));
        ScrollView scroll = new ScrollView(activity);
        scroll.setVerticalFadingEdgeEnabled(true);
        scroll.addView(body);
        all.addView(scroll, wide(0));
        return all;
    }

    private static String[] strings(JSONArray a) {
        String[] out = new String[a == null ? 0 : a.length()];
        for (int i = 0; i < out.length; i++) out[i] = a.optString(i);
        return out;
    }

    /** "SCENE AMBIENCE" -> "Scene ambience" */
    static String sentence(String s) {
        return s.isEmpty() ? s : s.substring(0, 1).toUpperCase(Locale.ROOT) + s.substring(1).toLowerCase(Locale.ROOT);
    }

    static String names(String s) {
        StringBuilder b = new StringBuilder();
        for (String w : s.split(" ")) b.append(b.length() > 0 ? " " : "").append(sentence(w));
        return b.toString();
    }

    // ---- the sheets ----

    View views(JSONObject s, Runnable close) {
        LinearLayout b = column();
        String[] titles = strings(s.optJSONArray("scenes"));
        for (int i = 0; i < titles.length; i++) titles[i] = names(titles[i]);
        chips(b, 2, titles, s.optInt("scene"), i -> {
            send("scene:" + i);
            close.run();
        });
        return sheet("Choose a view", b);
    }

    View sound(JSONObject s) {
        LinearLayout b = column();
        b.addView(text("Overall volume", 16, TEXT), wide(px(12)));
        b.addView(slider("Overall volume", s.optDouble("master"), v -> send("master:" + v)), wide(0));
        toggle(b, "Mute everything", s.optBoolean("muted"), on -> send("mute:" + (on ? 1 : 0)));
        heading(b, "Mix your own sound");
        JSONArray layers = s.optJSONArray("layers");
        for (int i = 0; layers != null && i < layers.length(); i++) {
            JSONObject l = layers.optJSONObject(i);
            String key = l.optString("key");
            String label = key.equals("ambience") ? "Sounds of the view" : sentence(l.optString("label"));
            LinearLayout row = new LinearLayout(activity);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.addView(text(label, 16, TEXT), new LinearLayout.LayoutParams(0,
                    ViewGroup.LayoutParams.WRAP_CONTENT, 1));
            String[] presets = strings(l.optJSONArray("presets"));
            if (presets.length > 1) {
                TextView p = chip(sentence(l.optString("preset")) + "  ▾", false, () -> { });
                p.setContentDescription(label + ": " + l.optString("preset") + ". Change");
                p.setOnClickListener(v -> pickPreset(key, label, presets, p));
                row.addView(p);
            }
            b.addView(row, wide(px(14)));
            b.addView(slider(label, l.optDouble("level"), v -> send("level:" + key + ":" + v)), wide(0));
        }
        return sheet("Sound", b);
    }

    private void pickPreset(String key, String label, String[] presets, TextView chip) {
        String[] shown = new String[presets.length];
        int now = -1;
        for (int i = 0; i < presets.length; i++) {
            shown[i] = sentence(presets[i]);
            if (chip.getText().toString().startsWith(shown[i] + "  ")) now = i;
        }
        new AlertDialog.Builder(activity).setTitle(label).setSingleChoiceItems(shown, now, (d, i) -> {
            send("preset:" + key + ":" + presets[i]);
            chip.setText(shown[i] + "  ▾");
            chip.setContentDescription(label + ": " + presets[i] + ". Change");
            d.dismiss();
        }).show();
    }

    View timer(JSONObject s, Runnable close) {
        LinearLayout b = column();
        long end = s.optLong("timerEnd");
        if (end > 0) {
            b.addView(text("Everything goes quiet at " + DateFormat.getTimeFormat(activity).format(new Date(end))
                    + ".", 16, TEXT), wide(px(10)));
            b.addView(chip("Turn the timer off", false, () -> {
                send("timer:0");
                close.run();
            }), wide(px(12)));
            heading(b, "Or start again with");
        } else {
            b.addView(text("The sound and the picture fade away together at the end.", 16, DIM), wide(px(10)));
        }
        String[] labels = new String[TIMER_MINUTES.length];
        for (int i = 0; i < labels.length; i++) {
            int m = TIMER_MINUTES[i];
            labels[i] = m < 60 ? m + " min" : m == 90 ? "1½ hours" : m == 60 ? "1 hour" : m / 60 + " hours";
        }
        chips(b, 3, labels, -1, i -> {
            send("timer:" + TIMER_MINUTES[i]);
            close.run();
        });
        heading(b, "When it ends");
        choice(b, new String[]{"Screen goes dark", "Dim night-light"}, s.optString("end").equals("dim") ? 1 : 0,
                i -> send("end:" + (i == 1 ? "dim" : "dark")));
        return sheet("Sleep timer", b);
    }

    /** One row of chips that stays open and moves its highlight. */
    private void choice(LinearLayout to, String[] labels, int selected, IntConsumer pick) {
        LinearLayout box = column();
        chips(box, labels.length > 3 ? 2 : labels.length, labels, selected, i -> {
            pick.accept(i);
            int at = to.indexOfChild(box);
            to.removeViewAt(at);
            LinearLayout again = column();
            to.addView(again, at, wide(0));
            choice(again, labels, i, pick);
        });
        to.addView(box, wide(0));
    }

    View settings(JSONObject s, Runnable close, Runnable about) {
        LinearLayout b = column();
        String[] variants = strings(s.optJSONArray("variants"));
        if (variants.length > 1) {
            heading(b, names(s.optString("title")));
            for (int i = 0; i < variants.length; i++) variants[i] = sentence(variants[i]);
            choice(b, variants, s.optInt("variant"), i -> send("variant:" + i));
        }
        heading(b, "Companion");
        JSONArray cs = s.optJSONArray("companions");
        String[] names = new String[cs == null ? 0 : cs.length()];
        int current = -1;
        for (int i = 0; i < names.length; i++) {
            names[i] = cs.optJSONObject(i).optString("name");
            if (cs.optJSONObject(i).optString("id").equals(s.optString("companion"))) current = i;
        }
        choice(b, names, current, i -> send("companion:" + cs.optJSONObject(i).optString("id")));
        toggle(b, "Keep on screen", s.optBoolean("pinned"), on -> send("pin:" + (on ? 1 : 0)));
        b.addView(chip("Say something", false, () -> {
            send("key:c");
            close.run();
        }), wide(px(8)));
        heading(b, "Picture");
        choice(b, new String[]{"Letters", "Smooth blocks"}, s.optString("mode").equals("blocks") ? 1 : 0,
                i -> send("mode:" + (i == 1 ? "blocks" : "ascii")));
        b.addView(text("Brightness", 16, TEXT), wide(px(16)));
        b.addView(slider("Brightness", s.optDouble("brightness"), v -> send("bright:" + v)), wide(0));
        toggle(b, "Change the view every few minutes", s.optBoolean("auto"), on -> send("auto:" + (on ? 1 : 0)));
        heading(b, "Letter size (larger saves battery)");
        String detail = s.optString("detail");
        choice(b, new String[]{"Small", "Normal", "Large"}, detail.equals("small") ? 0 : detail.equals("large") ? 2 : 1,
                i -> send("detail:" + new String[]{"small", "normal", "large"}[i]));
        b.addView(chip("About StasisKit", false, about), wide(px(22)));
        return sheet("Settings", b);
    }
}
