# Local Image Retrieval TODO (Mongo + uploads/)

1. **[x]** Modify `/index-file`: Persistent save to `uploads/{sid}-{uuid}-{name}.ext`, `page["local_filename"]` added for images, fixed finally/tmp bug.

**Code target:**
```
        tmp = UPLOAD_DIR / f"{uuid.uuid4()}{ext}"
        f.save(tmp)
        try:
            firebase_meta = upload_file_to_firebase(sid, f.filename, tmp, f.mimetype)
```
→ Change tmp to persistent `uploads/{sid}-{uuid}-{name}{ext}`, save `chunk["local_filename"] = persistent.name`, skip firebase_meta for images or optional.



2. **[x]** Add `@app.route("/uploads/<path:filename>")` to serve images.

3. **[x]** `/ask`: Add `local_filename`, `image_url` to context if image.

4. **[x]** Frontend: Show img in ctx-chunk if image_url (max 200px).

5. **[x]** Test: Re-upload images, query, verify image_url in context, img displays in panel.
6. **[x]** Enhanced image display: LLM guides to image URL in context, top_image_url shown prominently in UI.
7. **[x]** Multi-image ask flow: `/ask` now sends the top matched uploaded images back to the vision model for direct comparison and analysis.
8. **[x]** Multi-image UI: assistant responses can render a gallery of matched uploaded images instead of only one top image.
9. **[x]** Image generation path: `/ask` detects image-generation prompts, saves generated images under `generated/`, and returns them for inline display.


