import json
import re
from models.data_utils import stream_json_array


def load_data(filepath):
    """讀取原始 json 檔案 (大型 JSON 陣列用串流避免解碼錯誤)"""
    return list(stream_json_array(filepath))

def parse_mcq_structure(text):
    """
    將問題文字依照 <mask> 進行切割與分組。
    目的：找出連續的 mask 群組以及它們前面的文字上下文 (context)。
    """
    # 移除 <image> 標籤並清理多餘空白
    text = text.replace("<image>\n", " ").replace("<image>", " ").strip()
    
    # 使用 regex 切割，保留 <mask> 作為分隔符
    tokens = re.split(r'(<mask>)', text)
    
    groups = []
    current_group_indices = []
    current_context = ""
    global_mask_index = 0
    
    for token in tokens:
        if token == '<mask>':
            # 紀錄目前這個 mask 的全域索引 (0-based)
            current_group_indices.append(global_mask_index)
            global_mask_index += 1
        else:
            # 如果之前有正在累積的 mask 群組，遇到文字時表示該群組結束
            if current_group_indices:
                groups.append({
                    "indices": current_group_indices,
                    "context": current_context.strip().lower() # 儲存該群組「前方」的文字內容
                })
                current_group_indices = []
            
            # 更新 Context 為當前的文字片段
            current_context = token
    
    # 處理句子結尾如果是 mask 的情況
    if current_group_indices:
        groups.append({
            "indices": current_group_indices,
            "context": current_context.strip().lower()
        })
        
    return groups

def determine_roles_and_relation(text, groups):
    """
    根據關鍵字判斷題目意圖 (Relation) 以及指派 Anchor/Candidate 角色。
    """
    text_lower = text.lower()
    
    # 預設值
    relation = "unknown"
    anchors = []
    candidates = []
    
    # --- 邏輯 1: 最佳選擇 / 檢索任務 (Retrieval) ---
    # 關鍵字：best candidate, retrieval, assigned to, pick up...
    retrieval_keywords = ["best candidate", "best choice", "optimal choice", "assigned", "retrieval", "pick up", "suitable", "selected"]
    
    if any(k in text_lower for k in retrieval_keywords):
        relation = "best_candidate_retrieval"
        
        # 遍歷所有 mask 群組，看前後文是誰
        for g in groups:
            ctx = g['context']
            
            # 判斷 Anchor (主體/執行者/目的地): 搬運車, 貨架
            if any(w in ctx for w in ["transporter", "shelf", "robot", "vehicle", "agv"]):
                anchors.extend(g['indices'])
            
            # 判斷 Candidate (被選對象): 棧板, 緩衝區
            elif any(w in ctx for w in ["pallet", "buffer", "candidate", "choice", "within"]):
                candidates.extend(g['indices'])
            
            # 輔助判斷：有些句子結構是 "...transporter in <mask>"
            elif ctx.strip().endswith("in") and not candidates: 
                anchors.extend(g['indices'])
        
        # 補救措施：如果沒抓到關鍵字，通常 Retrieval 任務結構是 [Candidates] ... [Anchor]
        if not anchors and not candidates and len(groups) >= 2:
            candidates = groups[0]['indices'] # 第一群通常是選項
            anchors = groups[-1]['indices']   # 最後一群通常是目標

    # --- 邏輯 2: 左右判斷 (優先處理，避免 "farthest/nearest to the right" 被吃掉) ---
    elif any(
        k in text_lower
        for k in [
            "left",
            "leftmost",
            "left side",
            "right",
            "rightmost",
            "right side",
            "closest to the right",
            "closest to right",
            "nearest to the right",
            "closest to the left",
            "nearest to the left",
        ]
    ):
        if any(k in text_lower for k in ["right", "rightmost", "right side", "closest to the right", "closest to right", "nearest to the right"]):
            relation = "max_x"
        else:
            relation = "min_x"
        # 所有 mask 都是候選，無 anchor
        candidates = [idx for g in groups for idx in g["indices"]]

    # --- 邏輯 3: 空間關係 (Nearest/Farthest) ---
    # 關鍵字：nearest, closest, farthest（但不含左右）
    elif any(k in text_lower for k in ["nearest", "closest", "farthest", "furthest"]):
        relation = "nearest" if ("nearest" in text_lower or "closest" in text_lower) else "farthest"
        
        # 邏輯： "Which [Candidate] is nearest to [Anchor]?"
        for g in groups:
            ctx = g['context']
            # "to" 或 "from" 後面接的通常是基準點 (Anchor)
            if any(prep in ctx for prep in ["to the", "from the", "shelf", "transporter", "closest to", "nearest to"]):
                anchors.extend(g['indices'])
            else:
                candidates.extend(g['indices'])

    # --- 資料清理與完整性檢查 ---
    # 如果只有其中一種角色被指派，將剩下的 mask 自動歸類為另一種角色
    all_indices = [idx for g in groups for idx in g['indices']]
    assigned_indices = set(anchors + candidates)
    unassigned = [i for i in all_indices if i not in assigned_indices]
    
    if unassigned:
        if anchors and not candidates:
            candidates = unassigned
        elif candidates and not anchors:
            anchors = unassigned
    
    return relation, sorted(list(set(anchors))), sorted(list(set(candidates)))

def main():
    input_file = 'DLCV_Final1/train.json'
    output_file = 'outputs/mcq_gt_train_auto.json'
    
    try:
        data = load_data(input_file)
    except FileNotFoundError:
        print(f"錯誤: 找不到 {input_file}，請確認檔案位置。")
        return

    ground_truth_dataset = []

    print(f"開始處理 {len(data)} 筆資料...")

    for item in data:
        # 只處理 category 為 mcq 的項目
        if item.get('category') == 'mcq':
            # 抓取人類的問題 (假設第一句是 Human)
            q_text = next((c['value'] for c in item['conversations'] if c['from'] == 'human'), "")
            
            # 1. 解析結構
            mask_groups = parse_mcq_structure(q_text)
            
            # 2. 判斷關係與角色
            relation, anchors, candidates = determine_roles_and_relation(q_text, mask_groups)
            
            # 3. 建立 GT 項目
            ground_truth_dataset.append({
                "id": item['id'],
                "original_question": q_text,
                "processed_text": q_text.replace("<image>\n", "").strip(),
                "relation_label": relation,
                "anchor_mask_indices": anchors,
                "candidate_mask_indices": candidates,
                "total_masks": q_text.count("<mask>")
            })

    # 存檔
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(ground_truth_dataset, f, indent=2, ensure_ascii=False)

    print(f"處理完成！共生成 {len(ground_truth_dataset)} 筆標註資料。")
    print(f"檔案已儲存為: {output_file}")

if __name__ == "__main__":
    main()
