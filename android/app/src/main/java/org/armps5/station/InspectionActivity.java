package org.armps5.station;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.*;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.provider.MediaStore;
import android.view.View;
import android.widget.*;
import androidx.core.content.FileProvider;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.*;
import java.util.ArrayList;

public class InspectionActivity extends Activity {
    private final Handler handler = new Handler();
    private Station station;
    private LinearLayout body;
    private TextView result, detail, recommendation, mode;
    private ImageView image;
    private Spinner samples;
    private Button inspectButton, photoButton, cameraButton, live, retry;
    private long pinned, displayed;
    private String lastStatus = "";
    private boolean busy;
    private final Runnable poll = new Runnable() {
        public void run() { refresh(); handler.postDelayed(this, 500); }
    };
    private final String[] names = {"Intact bottle", "Small rim break", "Bore contamination", "Large rim break", "Rim contamination"};

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        station = Station.get(this);
        if (state != null) pinned = state.getLong("pinned");
        ScrollView scroll = new ScrollView(this);
        body = new LinearLayout(this);
        body.setOrientation(LinearLayout.VERTICAL);
        int pad = dp(16);
        body.setPadding(pad, pad, pad, pad);
        body.setBackgroundColor(Color.rgb(245,247,242));
        scroll.addView(body);
        setContentView(scroll);
        text("Bottle inspection", 27);
        mode = text("Live inspections", 14);
        samples = new Spinner(this);
        samples.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, names));
        body.addView(samples);
        LinearLayout actions = row();
        inspectButton = button(actions, "Inspect sample", () -> {
            int i = samples.getSelectedItemPosition();
            String name = "part-0" + (i + 1) + ".png";
            inspect(name, () -> getAssets().open("samples/" + name));
        });
        photoButton = button(actions, "Open photo", () -> {
            Intent pick = new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("image/*").addCategory(Intent.CATEGORY_OPENABLE);
            startActivityForResult(pick, 1);
        });
        cameraButton = button(actions, "Camera", this::capture);
        result = text("Ready", 25);
        image = new ImageView(this);
        image.setScaleType(ImageView.ScaleType.FIT_CENTER);
        body.addView(image, new LinearLayout.LayoutParams(-1, dp(200)));
        detail = text("", 16);
        recommendation = text("", 17);
        LinearLayout navigation = row();
        button(navigation, "History", this::history);
        live = button(navigation, "Return to live", () -> { pinned = 0; refresh(); });
        retry = button(navigation, "Retry advice", () -> station.retry(displayed));
        retry.setVisibility(View.GONE);
        live.setVisibility(View.GONE);
    }

    private int dp(int value) { return Math.round(value * getResources().getDisplayMetrics().density); }
    private TextView text(String label, int size) {
        TextView view = new TextView(this);
        view.setTextColor(Color.rgb(24,54,48)); view.setTextSize(size); view.setText(label);
        view.setPadding(0, dp(4), 0, dp(4)); body.addView(view);
        return view;
    }
    private LinearLayout row() {
        LinearLayout row = new LinearLayout(this); body.addView(row); return row;
    }
    private Button button(LinearLayout row, String label, Runnable click) {
        Button button = new Button(this);
        button.setAllCaps(false); button.setTextSize(13); button.setText(label);
        button.setOnClickListener(v -> click.run()); row.addView(button, new LinearLayout.LayoutParams(0, -2, 1));
        return button;
    }
    private File captureFile() { return new File(new File(getCacheDir(),"capture"),"bottle.jpg"); }
    private void capture() {
        try {
            File file = captureFile();
            file.getParentFile().mkdirs();
            Uri uri = FileProvider.getUriForFile(this, getPackageName()+".capture",file);
            Intent take = new Intent(MediaStore.ACTION_IMAGE_CAPTURE).putExtra(MediaStore.EXTRA_OUTPUT, uri);
            take.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
            startActivityForResult(take, 2);
        } catch (Exception e) { Toast.makeText(this,"Camera unavailable. Use Open photo.",Toast.LENGTH_LONG).show(); }
    }
    @Override protected void onActivityResult(int request, int status, Intent data) {
        super.onActivityResult(request, status, data);
        if (status != RESULT_OK) return;
        if (request == 2) inspect("Camera", () -> new FileInputStream(captureFile()));
        if (request == 1 && data != null && data.getData() != null) {
            Uri uri = data.getData();
            inspect("Selected photo", () -> getContentResolver().openInputStream(uri));
        }
    }
    @Override protected void onSaveInstanceState(Bundle state) { super.onSaveInstanceState(state); state.putLong("pinned", pinned); }
    @Override protected void onResume() { super.onResume(); handler.post(poll); }
    @Override protected void onPause() { handler.removeCallbacks(poll); super.onPause(); }
    private void setBusy(boolean value) {
        busy = value;
        for (Button button : new Button[]{inspectButton, photoButton, cameraButton}) button.setEnabled(!value);
    }
    private void inspect(String label, Station.Source source) {
        if (busy) return;
        pinned = 0; setBusy(true); mode.setText("Inspecting on this device…");
        station.inspect(label, source, error -> runOnUiThread(() -> {
            if (isDestroyed()) return;
            setBusy(false); refresh();
            if (error != null) new AlertDialog.Builder(this).setTitle("Inspection failed").setMessage(error)
                    .setPositiveButton("Close", null).show();
        }));
    }
    private void history() {
        ArrayList<Long> ids = new ArrayList<>(); ArrayList<String> labels = new ArrayList<>();
        try (Cursor c = station.db.rawQuery("SELECT id,source,json_extract(finding,'$.decision') FROM inspections ORDER BY id DESC LIMIT 100",null)) {
            while (c.moveToNext()) { ids.add(c.getLong(0)); labels.add("#"+c.getLong(0)+"   "+c.getString(2)+"   "+c.getString(1)); }
        }
        if (ids.isEmpty()) { Toast.makeText(this, "No saved inspections", Toast.LENGTH_SHORT).show(); return; }
        new AlertDialog.Builder(this).setTitle("Inspection history").setItems(labels.toArray(new String[0]),
                (a,i)->{ pinned=ids.get(i); refresh(); }).show();
    }
    private void refresh() {
        mode.setText(busy ? "Inspecting on this device…" : pinned == 0 ? "Live inspections" : "Viewing history");
        live.setVisibility(pinned == 0 ? View.GONE : View.VISIBLE);
        String filter = pinned == 0 ? "" : " WHERE id=?";
        String[] args = pinned == 0 ? null : new String[]{Long.toString(pinned)};
        try (Cursor c = station.db.rawQuery("SELECT id,source,finding,status,advice FROM inspections"+filter+" ORDER BY id DESC LIMIT 1", args)) {
            if (!c.moveToFirst()) return;
            long id = c.getLong(0); String status = c.getString(3);
            if (displayed == id && status.equals(lastStatus)) return;
            JSONObject f = new JSONObject(c.getString(2));
            if (displayed != id) {
                try (Cursor pic = station.db.rawQuery("SELECT preview FROM inspections WHERE id=?",new String[]{Long.toString(id)})) {
                    if (pic.moveToFirst()) {
                        byte[] bytes = pic.getBlob(0);
                        Bitmap bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.length).copy(Bitmap.Config.ARGB_8888,true);
                        JSONArray box = f.optJSONArray("box");
                        if (box != null) {
                            float sx = (float)bitmap.getWidth()/f.getInt("width"), sy = (float)bitmap.getHeight()/f.getInt("height");
                            Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
                            paint.setColor(Color.rgb(255,166,0)); paint.setStrokeWidth(5); paint.setStyle(Paint.Style.STROKE);
                            new Canvas(bitmap).drawRect(box.getInt(0)*sx,box.getInt(1)*sy,box.getInt(2)*sx,box.getInt(3)*sy,paint);
                        }
                        image.setImageBitmap(bitmap);
                    }
                }
            }
            displayed = id; lastStatus = status;
            result.setText(f.getString("decision")+"   ·   "+c.getString(1));
            detail.setText(f.has("quality_reason") ? f.getString("quality_reason") :
                f.getString("defect")+"   ·   "+f.getString("severity")+" severity"+
                (f.isNull("clock") ? "" : "   ·   "+f.getString("clock"))+"\nVision   "+f.getDouble("vision_ms")+" ms");
            String advisory = c.getString(4);
            if (status.equals("ready")) {
                JSONObject a = new JSONObject(advisory);
                recommendation.setText(a.getString("text")+"\nLlama · ExecuTorch · "+a.getLong("response_ms")+" ms");
            } else if (status.equals("unavailable")) recommendation.setText("Hold remains in effect. "+advisory);
            else if (status.equals("withheld")) recommendation.setText("Hold remains in effect. Model response withheld.");
            else recommendation.setText(status.equals("pending") ? "Hold recorded. Generating local Llama advice…" : "");
            retry.setVisibility(status.equals("unavailable") || status.equals("withheld") ? View.VISIBLE : View.GONE);
        } catch (Exception e) { recommendation.setText("Cannot display inspection: "+e.getMessage()); }
    }
}
