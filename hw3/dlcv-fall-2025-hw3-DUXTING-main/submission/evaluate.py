import os
import sys
import json
import math
from collections import defaultdict
from argparse import ArgumentParser
from PIL import Image
import clip
import torch
import language_evaluation

"""
You can run this evaluation code by the following command:
```
python3 evaluate.py --pred_file <output_json_file_path> --images_root <image_folder_path> --annotation_file <annotation_json_file_path>
``` 
"""

def readJSON(file_path):
    try:
        with open(file_path) as f:
            data = json.load(f)
        return data
    except:
        return None


def getGTCaptions(annotations):
    img_id_to_name = {}
    for img_info in annotations["images"]:
        img_name = img_info["file_name"].replace(".jpg", "")
        img_id_to_name[img_info["id"]] = img_name

    img_name_to_gts = defaultdict(list)
    for ann_info in annotations["annotations"]:
        img_id = ann_info["image_id"]
        img_name = img_id_to_name[img_id]
        img_name_to_gts[img_name].append(ann_info["caption"])
    # Convert to a plain dict so we don't accidentally create
    # new keys when accessing missing annotations.
    return dict(img_name_to_gts)


def reconcile_predictions(predictions, gts):
    pred_keys = set(predictions.keys())
    gt_keys = set(gts.keys())
    missing = gt_keys - pred_keys
    extra = pred_keys - gt_keys

    if missing:
        missing_examples = ", ".join(sorted(missing)[:5])
        raise ValueError(
            f"Prediction file is missing {len(missing)} images compared to annotations "
            f"(e.g. {missing_examples}). Please regenerate predictions with the matching annotation file."
        )

    if extra:
        extra_examples = ", ".join(sorted(extra)[:5])
        print(
            f"[WARN] Dropping {len(extra)} predictions not present in annotations "
            f"(e.g. {extra_examples}).",
            flush=True,
        )
        for key in extra:
            predictions.pop(key, None)

    return predictions


class CIDERScore:
    def __init__(self):
        self.evaluator = language_evaluation.CocoEvaluator(coco_types=["CIDEr"])

    def __call__(self, predictions, gts):
        """
        Input:
            predictions: dict of str
            gts:         dict of list of str
        Return:
            cider_score: float
        """
        # Collect predicts and answers
        predicts = []
        answers = []
        for img_name in sorted(predictions.keys()):
            predicts.append(predictions[img_name])
            answers.append(gts[img_name])
        
        # Compute CIDEr score
        results = self.evaluator.run_evaluation(predicts, answers)
        return results['CIDEr']


class CLIPScore:
    def __init__(self):
        preferred_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = preferred_device
        try:
            self.model, self.preprocess = clip.load("ViT-B/32", device=self.device, jit=False)
        except Exception as exc:
            print(f"[WARN] Failed to initialize CLIP on {self.device}: {exc}. Falling back to CPU.")
            self.device = "cpu"
            self.model, self.preprocess = clip.load("ViT-B/32", device=self.device, jit=False)
        self.model.eval()

    def __call__(self, predictions, images_root):
        """
        Input:
            predictions: dict of str
            images_root: str
        Return:
            clip_score: float
        """
        total_score = 0.0
        count = 0

        for img_name in sorted(predictions.keys()):
            pred_caption = predictions[img_name]
            image_path = os.path.join(images_root, f"{img_name}.jpg")
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                total_score += self.getCLIPScore(image, pred_caption[:])
                count += 1
        return total_score / max(count, 1)

    def getCLIPScore(self, image, caption):
        """
        This function computes CLIPScore based on the pseudocode in the slides.
        Input:
            image: PIL.Image
            caption: str
        Return:
            cilp_score: float
        """
        image_input = self.preprocess(image).unsqueeze(0)
        text_input = clip.tokenize([caption], truncate=True)
        image_input = image_input.to(self.device)
        text_input = text_input.to(self.device)

        with torch.no_grad():
            image_features = self.model.encode_image(image_input).float()
            text_features = self.model.encode_text(text_input).float()
            image_features = torch.nn.functional.normalize(image_features, dim=-1, eps=1e-6)
            text_features = torch.nn.functional.normalize(text_features, dim=-1, eps=1e-6)
            cos_sim = torch.sum(image_features * text_features, dim=-1).item()
        if math.isnan(cos_sim):
            return 0.0
        return 2.5 * max(cos_sim, 0.0)


def main(args):
    # Read data
    predictions = readJSON(args.pred_file)
    annotations = readJSON(args.annotation_file)

    # Preprocess annotation file
    gts = getGTCaptions(annotations)

    # Check predictions content is correct
    assert type(predictions) is dict
    predictions = reconcile_predictions(predictions, gts)
    assert set(predictions.keys()) == set(gts.keys())
    assert all([type(pred) is str for pred in predictions.values()])

    # CIDErScore
    cider_score = CIDERScore()(predictions, gts)

    # CLIPScore
    clip_score = CLIPScore()(predictions, args.images_root)
    
    # print(f"CIDEr: {cider_score}")
    print(f"CIDEr: {cider_score} | CLIPScore: {clip_score}", flush=True)

if __name__ == "__main__":
    parser = ArgumentParser()

    parser.add_argument("--pred_file", help="Prediction json file")
    parser.add_argument("--images_root", default="p2_data/images/val/", help="Image root")
    parser.add_argument("--annotation_file", default="p2_data/val.json", help="Annotation json file")

    args = parser.parse_args()

    main(args)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
