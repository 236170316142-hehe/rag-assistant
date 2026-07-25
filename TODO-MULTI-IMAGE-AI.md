# Multi-Image AI Assistant Enhancement Tracker (New Feature)

## Current Status
Project already supports:
- Multi-image upload/index (OCR + NVIDIA vision desc → RAG chunks)
- Retrieval/matched_images in /ask (multimodal LLM analyzes top images + context)
- Display uploaded images (gallery in responses, ctx chunks)
- Image generation (Flux on intent)
- Persistent uploads/generated serving

Enhance for specific image refs, persistent gallery, better multi-analysis.

## Steps
1. ✅ Analyzed all files - feature mostly exists, plan enhancements
2. ✅ Created this TODO
3. ✅ Added /session/{sid}/images GET endpoint (list all source_kind=image chunks from Mongo)
4. ✅ Enhanced app.py /ask:
   - Detects \"show image [name/index]\" → specific top_image_url + note
   - Sends top-6 images for analysis (matched_images[:6])
   - Updated system prompt for AI-like behavior, multi-image comparison, show confirm
5. Update index.html:
   - New sidebar tab 'Images' → fetch /session-images, gallery indices/names
   - Query autocomplete @image1 etc.
   - Show top_image_url img in bubble if present
6. pip install -r requirements.txt (ensure deps)
7. Test multi-image flows
8. Update other TODOs
9. attempt_completion
