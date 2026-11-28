package org.armps5.station;

import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.os.Debug;
import android.os.SystemClock;
import android.util.Log;

import com.chaquo.python.PyObject;
import com.chaquo.python.Python;
import org.json.JSONObject;
import org.pytorch.executorch.extension.llm.LlmCallback;
import org.pytorch.executorch.extension.llm.LlmGenerationConfig;
import org.pytorch.executorch.extension.llm.LlmModule;

import java.io.*;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

final class Station {
    private static Station instance;
    static synchronized Station get(Context context) {
        if (instance == null) instance = new Station(context.getApplicationContext());
        return instance;
    }

    final SQLiteDatabase db;
    private final Context context;
    private final ExecutorService vision = Executors.newSingleThreadExecutor();
    private final ExecutorService advice = Executors.newSingleThreadExecutor();
    private PyObject bridge;
    private LlmModule model;

    private Station(Context context) {
        this.context = context;
        db = context.openOrCreateDatabase("inspections.db", Context.MODE_PRIVATE, null);
        db.enableWriteAheadLogging();
        db.execSQL("CREATE TABLE IF NOT EXISTS inspections (id INTEGER PRIMARY KEY, time_ms INTEGER NOT NULL, source TEXT NOT NULL, finding TEXT NOT NULL, preview BLOB NOT NULL, status TEXT NOT NULL, advice TEXT)");
        vision.execute(() -> {
            try (Cursor c = db.rawQuery("SELECT id,finding FROM inspections WHERE status='pending' ORDER BY id", null)) {
                while (c.moveToNext()) queueAdvice(c.getLong(0), c.getString(1));
            }
        });
    }

    private synchronized PyObject pipeline() throws IOException {
        if (bridge != null) return bridge;
        File dir = new File(context.getFilesDir(), "vision");
        if (!dir.isDirectory() && !dir.mkdirs()) throw new IOException("Cannot prepare vision files.");
        String[] names = {"vision.py", "surface.py", "advice_text.py", "reference.npz", "texture.npz", "surface-trees.npz"};
        for (String name : names) {
            try (InputStream source = context.getAssets().open(name);
                 OutputStream dest = new FileOutputStream(new File(dir, name))) {
                byte[] buf = new byte[65536];
                for (int count; (count = source.read(buf)) != -1;) dest.write(buf, 0, count);
            }
        }
        PyObject module = Python.getInstance().getModule("station");
        module.callAttr("initialize", dir.toString());
        bridge = module;
        return bridge;
    }

    interface Source { InputStream open() throws IOException; }
    interface Completion { void finished(String error); }

    void inspect(String label, Source source, Completion completion) {
        vision.execute(() -> {
            try (InputStream input = source.open()) {
                if (input == null) throw new IOException("Cannot open image.");
                ByteArrayOutputStream bytes = new ByteArrayOutputStream();
                byte[] buf = new byte[65536];
                for (int n; (n = input.read(buf)) != -1;) {
                    if (bytes.size() + n > 24 * 1024 * 1024) throw new IOException("Choose an image smaller than 24 MB.");
                    bytes.write(buf, 0, n);
                }
                List<PyObject> result = pipeline().callAttr("inspect", (Object) bytes.toByteArray()).asList();
                String finding = result.get(0).toString();
                boolean hold = new JSONObject(finding).getString("decision").equals("HOLD");
                ContentValues row = new ContentValues();
                row.put("time_ms", System.currentTimeMillis());
                row.put("source", label);
                row.put("finding", finding);
                row.put("preview", result.get(1).toJava(byte[].class));
                row.put("status", hold ? "pending" : "not needed");
                long id = db.insertOrThrow("inspections", null, row);
                if (hold) queueAdvice(id, finding);
                completion.finished(null);
            } catch (Exception | LinkageError e) {
                Log.e("PS5Station", "Inspection failed", e);
                completion.finished(e.toString());
            }
        });
    }

    private void queueAdvice(long id, String finding) {
        advice.execute(() -> {
            ContentValues update = new ContentValues();
            long start = SystemClock.elapsedRealtime();
            try {
                PyObject py = pipeline();
                if (model == null) {
                    File dir = new File(context.getFilesDir(), "models");
                    File weights = new File(dir, "llama.pte"), tokenizer = new File(dir, "tokenizer.json");
                    if (!weights.isFile() || !tokenizer.isFile())
                        throw new IOException("Install the verified model and tokenizer using the Android setup guide.");
                    LlmModule candidate = new LlmModule(weights.toString(), tokenizer.toString(), 0f);
                    try { candidate.load(); }
                    catch (Exception | LinkageError e) { candidate.close(); throw e; }
                    model = candidate;
                }
                model.resetContext();
                StringBuilder tokens = new StringBuilder();
                String[] stats = {null}, error = {null};
                LlmCallback callback = new LlmCallback() {
                    public void onResult(String token) { tokens.append(token); }
                    public void onStats(String json) { stats[0] = json; }
                    public void onError(int code, String message) { error[0] = code + ": " + message; }
                };
                LlmGenerationConfig config = LlmGenerationConfig.create().echo(false).numBos(0)
                        .temperature(0f).maxNewTokens(12).seqLen(256).build();
                model.generate(py.callAttr("prompt", finding).toString(), config, callback);
                if (error[0] != null) throw new IOException(error[0]);
                JSONObject record = new JSONObject(py.callAttr("advisory", finding, tokens.toString(),
                        SystemClock.elapsedRealtime()-start).toString());
                if (stats[0] != null) record.put("runtime_stats", new JSONObject(stats[0]));
                record.put("app_pss_kib", Debug.getPss());
                update.put("advice", record.toString());
                update.put("status", record.getBoolean("generated_text_accepted") ? "ready" : "withheld");
            } catch (Exception | LinkageError e) {
                Log.e("PS5Station", "Advisory failed", e);
                update.put("status", "unavailable");
                update.put("advice", e.toString());
            }
            db.update("inspections", update, "id=?", new String[]{Long.toString(id)});
        });
    }

    void retry(long id) {
        String[] args = {Long.toString(id)};
        ContentValues values = new ContentValues();
        values.put("status", "pending");
        if (db.update("inspections", values, "id=? AND status IN ('unavailable','withheld')", args) != 1) return;
        try (Cursor c = db.rawQuery("SELECT finding FROM inspections WHERE id=?", args)) {
            if (c.moveToFirst()) queueAdvice(id, c.getString(0));
        }
    }
}
