// SPDX-License-Identifier: AGPL-3.0-or-later
package io.github.whp199.stasiskit;

import android.content.Context;
import android.opengl.GLES30;
import android.opengl.GLSurfaceView;
import android.util.Log;

import java.nio.ByteBuffer;

import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

/** Draws the latest frame: a grid of cells, each a glyph mask blended between two colours by the GPU. */
public class GridView extends GLSurfaceView implements GLSurfaceView.Renderer {
    private static final int ACROSS = 32, MAX_GLYPHS = 1024;      // the atlas texture's layout

    private static final String VERTEX = "#version 300 es\n"
            + "void main(){vec2 p=vec2(float((gl_VertexID&1)<<2)-1.0,float((gl_VertexID&2)<<1)-1.0);"
            + "gl_Position=vec4(p,0.0,1.0);}";
    private static final String FRAGMENT = "#version 300 es\n"
            + "precision highp float;precision highp int;\n"
            + "uniform highp sampler2D uFg;uniform highp sampler2D uBg;uniform highp sampler2D uAtlas;\n"
            + "uniform ivec2 uCell;uniform ivec2 uGrid;uniform ivec2 uOrigin;uniform int uHeight;\n"
            + "out vec4 color;\n"
            + "void main(){\n"
            + " ivec2 p=ivec2(int(gl_FragCoord.x),uHeight-1-int(gl_FragCoord.y))-uOrigin;\n"
            + " ivec2 size=uGrid*uCell;\n"
            + " if(p.x<0||p.y<0||p.x>=size.x||p.y>=size.y){color=vec4(0.0,0.0,0.0,1.0);return;}\n"
            + " ivec2 c=p/uCell;ivec2 q=p-c*uCell;\n"
            + " vec4 f=texelFetch(uFg,c,0);vec4 b=texelFetch(uBg,c,0);\n"
            + " int id=int(f.a*255.0+0.5)+256*int(b.a*255.0+0.5);\n"
            + " float m=texelFetch(uAtlas,ivec2(id%" + ACROSS + ",id/" + ACROSS + ")*uCell+q,0).r;\n"
            + " color=vec4(mix(b.rgb,f.rgb,m),1.0);\n"
            + "}";

    private final float density;
    private int program;
    private volatile int width, height;
    private final int[] tex = new int[3];
    private Session.Atlas uploaded;

    public GridView(Context context) {
        super(context);
        density = getResources().getDisplayMetrics().density;
        setEGLContextClientVersion(3);
        setPreserveEGLContextOnPause(true);
        setRenderer(this);
        setRenderMode(RENDERMODE_WHEN_DIRTY);
    }

    @Override
    public void onSurfaceCreated(GL10 gl, EGLConfig config) {
        program = GLES30.glCreateProgram();
        for (int i = 0; i < 2; i++) {
            int s = GLES30.glCreateShader(i == 0 ? GLES30.GL_VERTEX_SHADER : GLES30.GL_FRAGMENT_SHADER);
            GLES30.glShaderSource(s, i == 0 ? VERTEX : FRAGMENT);
            GLES30.glCompileShader(s);
            String log = GLES30.glGetShaderInfoLog(s);
            if (!log.isEmpty()) Log.w("StasisKit", "shader: " + log);
            GLES30.glAttachShader(program, s);
        }
        GLES30.glLinkProgram(program);
        GLES30.glUseProgram(program);
        GLES30.glGenTextures(3, tex, 0);
        String[] names = {"uFg", "uBg", "uAtlas"};
        for (int i = 0; i < 3; i++) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0 + i);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex[i]);
            for (int p : new int[]{GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_TEXTURE_MAG_FILTER})
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, p, GLES30.GL_NEAREST);
            for (int p : new int[]{GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_TEXTURE_WRAP_T})
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, p, GLES30.GL_CLAMP_TO_EDGE);
            GLES30.glUniform1i(GLES30.glGetUniformLocation(program, names[i]), i);
        }
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1);
        uploaded = null;
    }

    @Override
    public void onSurfaceChanged(GL10 gl, int w, int h) {
        width = w;
        height = h;
        GLES30.glViewport(0, 0, w, h);
        reportSize();
    }

    /** Tells the session how large the picture is (nothing before there is a surface: onSurfaceChanged will). */
    void reportSize() {
        if (width > 0) Session.I.send("size:" + width + ":" + height + ":" + density);
    }

    @Override
    public void onDrawFrame(GL10 gl) {
        Session.Frame f = Session.I.frame;
        if (f == null || f.atlas == null) {
            GLES30.glClearColor(0, 0, 0, 1);
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT);
            return;
        }
        Session.Atlas a = f.atlas;
        if (a != uploaded) {
            uploadAtlas(a);
            uploaded = a;
        }
        int layer = f.cols * f.rows * 4;
        ByteBuffer cells = ByteBuffer.allocateDirect(layer * 2);
        cells.put(f.cells, 0, layer * 2);
        for (int i = 0; i < 2; i++) {
            cells.position(i * layer);
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0 + i);
            GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, f.cols, f.rows, 0,
                    GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, cells);
        }
        int left = Math.max(0, (width - f.cols * a.cw) / 2), top = Math.max(0, (height - f.rows * a.ch) / 2);
        GLES30.glUniform2i(GLES30.glGetUniformLocation(program, "uCell"), a.cw, a.ch);
        GLES30.glUniform2i(GLES30.glGetUniformLocation(program, "uGrid"), f.cols, f.rows);
        GLES30.glUniform2i(GLES30.glGetUniformLocation(program, "uOrigin"), left, top);
        GLES30.glUniform1i(GLES30.glGetUniformLocation(program, "uHeight"), height);
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3);
    }

    private static void uploadAtlas(Session.Atlas a) {
        int n = Math.min(a.count, MAX_GLYPHS), stride = ACROSS * a.cw, down = (n + ACROSS - 1) / ACROSS;
        ByteBuffer px = ByteBuffer.allocateDirect(stride * down * a.ch);
        for (int g = 0; g < n; g++) {
            int x = g % ACROSS * a.cw, y = g / ACROSS * a.ch;
            for (int row = 0; row < a.ch; row++) {
                px.position((y + row) * stride + x);
                px.put(a.masks, (g * a.ch + row) * a.cw, a.cw);
            }
        }
        px.position(0);
        GLES30.glActiveTexture(GLES30.GL_TEXTURE2);
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_R8, stride, down * a.ch, 0,
                GLES30.GL_RED, GLES30.GL_UNSIGNED_BYTE, px);
    }
}
