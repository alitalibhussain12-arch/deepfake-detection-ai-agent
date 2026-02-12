import os
import json

from deepfake_detector.inference.predict_video import predict_video


def prompt_path(prompt_text, required=True):
    while True:
        p = input(prompt_text).strip()
        if not p and not required:
            return None
        if os.path.exists(p):
            return p
        print("Path does not exist. Please enter a valid path.")


def main():
    print("Simple interactive runner for deepfake_detector")
    video = prompt_path("Enter absolute path to video: ")

    use_dummy = input("Use dummy mode? [y/N]: ").strip().lower() == "y"
    model = None
    if not use_dummy:
        model = prompt_path("Enter absolute path to model (.pt/.pth): ")

    try:
        frame_step = int(input("Frame step (sample every N frames) [default 5]: ") or 5)
    except ValueError:
        frame_step = 5

    try:
        face_size = int(input("Face size (px) [default 224]: ") or 224)
    except ValueError:
        face_size = 224

    try:
        threshold = float(input("Threshold [default 0.5]: ") or 0.5)
    except ValueError:
        threshold = 0.5

    out_json = input("Output JSON path [results_interactive.json]: ") or "results_interactive.json"

    print("Running inference...")
    results = predict_video(
        video,
        model,
        device=None,
        frame_step=frame_step,
        face_size=face_size,
        threshold=threshold,
        use_dummy=use_dummy,
    )

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Done.")
    print("Final label:", results["final_label"]) 
    print("Average fake prob:", results["average_fake_prob"]) 
    print("Wrote results to", out_json)


if __name__ == "__main__":
    main()
