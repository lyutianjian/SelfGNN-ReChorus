"""
MIND-large 数据集处理脚本
将原始 MIND-large 数据转换为 CTR 与 Top-k 任务格式。
"""

import os
import json
import zipfile
import urllib.request
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

DATASET = "MIND_large"
RAW_PATH = os.path.join(".", DATASET)
CTR_PATH = "./MINDCTR/"
TOPK_PATH = "./MINDTOPK/"
RANDOM_SEED = 0
NEG_ITEMS = 99


def ensure_archives_ready() -> bool:
    """检查压缩包是否就绪。需要将 MINDlarge.zip 与 MINDlarge_dev.zip 放在 RAW_PATH 下。"""
    train_zip = os.path.join(RAW_PATH, "MINDlarge.zip")
    dev_zip = os.path.join(RAW_PATH, "MINDlarge_dev.zip")
    if os.path.exists(train_zip) and os.path.exists(dev_zip):
        return True
    print("请从 https://msnews.github.io/ 下载 MINDlarge.zip 和 MINDlarge_dev.zip 放到", RAW_PATH)
    return False


def unzip_archives() -> bool:
    """解压训练与验证压缩包。"""
    try:
        os.makedirs(os.path.join(RAW_PATH, "train"), exist_ok=True)
        os.makedirs(os.path.join(RAW_PATH, "dev"), exist_ok=True)

        with zipfile.ZipFile(os.path.join(RAW_PATH, "MINDlarge.zip"), "r") as f:
            for file in f.namelist():
                f.extract(file, os.path.join(RAW_PATH, "train"))

        with zipfile.ZipFile(os.path.join(RAW_PATH, "MINDlarge_dev.zip"), "r") as f:
            for file in f.namelist():
                f.extract(file, os.path.join(RAW_PATH, "dev"))
        return True
    except Exception as e:  # pragma: no cover - 环境相关
        print("解压失败:", e)
        return False


def load_interactions() -> Tuple[List[List[str]], Dict[str, int], Dict[str, int]]:
    """读取 behaviors.tsv 交互数据。"""
    interactions: List[List[str]] = []
    user_freq, item_freq = {}, {}

    for sub in ["train", "dev"]:
        file = os.path.join(RAW_PATH, sub, "behaviors.tsv")
        if not os.path.exists(file):
            print("缺少文件:", file)
            return [], {}, {}
        with open(file, encoding="utf-8") as f:
            for line in tqdm(f, desc=f"load {sub}"):
                parts = line.strip().split("\t")
                if len(parts) < 5:
                    continue
                sid, uid, time_str = parts[0], parts[1], parts[2]
                impressions = parts[4].split(" ")
                for imp in impressions:
                    if "-" not in imp:
                        continue
                    iid, label = imp.split("-")
                    interactions.append([sid, uid, time_str, iid, label])
                    if int(label) == 1:
                        user_freq[uid] = user_freq.get(uid, 0) + 1
                        item_freq[iid] = item_freq.get(iid, 0) + 1
    return interactions, user_freq, item_freq


def filter_5core(interactions: List[List[str]], user_freq: Dict[str, int], item_freq: Dict[str, int]):
    """5-core 过滤，用户与物品至少出现 5 次正反馈。"""
    select_uid, select_iid = [], []
    for u in user_freq:
        if user_freq[u] >= 5:
            select_uid.append(u)
    for i in item_freq:
        if item_freq[i] >= 5:
            select_iid.append(i)
    print(f"User: {len(select_uid)}/{len(user_freq)}, Item: {len(select_iid)}/{len(item_freq)}")

    while len(select_uid) < len(user_freq) or len(select_iid) < len(item_freq):
        select_uid = set(select_uid)
        select_iid = set(select_iid)
        user_freq, item_freq = {}, {}
        interactions_5core = []
        for line in tqdm(interactions, desc="5-core"):
            uid, iid, label = line[1], line[3], line[-1]
            if uid in select_uid and iid in select_iid:
                interactions_5core.append(line)
                if int(label) == 1:
                    user_freq[uid] = user_freq.get(uid, 0) + 1
                    item_freq[iid] = item_freq.get(iid, 0) + 1
        interactions = interactions_5core
        select_uid, select_iid = [], []
        for u in user_freq:
            if user_freq[u] >= 5:
                select_uid.append(u)
        for i in item_freq:
            if item_freq[i] >= 5:
                select_iid.append(i)
        print(f"User: {len(select_uid)}/{len(user_freq)}, Item: {len(select_iid)}/{len(item_freq)}")

    print(f"Selected Interactions: {len(interactions)}, Users: {len(select_uid)}, Items: {len(select_iid)}")
    return interactions


def build_interaction_df(interactions: List[List[str]]) -> pd.DataFrame:
    """构建带时间上下文的 DataFrame。"""
    # 清理可能多出的列
    interactions = [row[:5] for row in interactions]

    fmt = "%m/%d/%Y %I:%M:%S %p"
    ts, unix_time = [], []
    for row in tqdm(interactions, desc="timestamp"):
        t = datetime.strptime(row[2], fmt)
        ts.append(t)
        unix_time.append(t.timestamp())

    df = pd.DataFrame(interactions, columns=["session_id", "user_id", "time_str", "news_id", "label"])
    df["time"] = unix_time
    df["timestamp"] = ts
    df["hour"] = df["timestamp"].apply(lambda x: x.hour)
    df["weekday"] = df["timestamp"].apply(lambda x: x.weekday())
    df["date"] = df["timestamp"].apply(lambda x: x.date())

    def get_time_range(hour: int) -> int:
        if 5 <= hour <= 8:
            return 0
        if 8 < hour < 11:
            return 1
        if 11 <= hour <= 12:
            return 2
        if 12 < hour <= 15:
            return 3
        if 15 < hour <= 17:
            return 4
        if 18 <= hour <= 19:
            return 5
        if 19 < hour <= 21:
            return 6
        if hour > 21:
            return 7
        return 8

    df["period"] = df["hour"].apply(get_time_range)
    min_date = df["date"].min()
    df["day"] = (df["date"] - min_date).apply(lambda x: x.days)
    return df


def prepare_ctr(df: pd.DataFrame) -> None:
    os.makedirs(CTR_PATH, exist_ok=True)
    interaction_ctr = df.copy()
    interaction_ctr.rename(
        columns={
            "hour": "c_hour_c",
            "weekday": "c_weekday_c",
            "period": "c_period_c",
            "day": "c_day_f",
            "user_id": "original_user_id",
        },
        inplace=True,
    )

    user2newid = dict(zip(sorted(interaction_ctr.original_user_id.unique()), range(1, interaction_ctr.original_user_id.nunique() + 1)))
    interaction_ctr["user_id"] = interaction_ctr.original_user_id.apply(lambda x: user2newid[x])

    item2newid = dict(zip(sorted(interaction_ctr.news_id.unique()), range(1, interaction_ctr.news_id.nunique() + 1)))
    interaction_ctr["item_id"] = interaction_ctr["news_id"].apply(lambda x: item2newid[x])
    interaction_ctr.sort_values(by=["user_id", "time"], inplace=True)
    interaction_ctr = interaction_ctr.reset_index(drop=True)

    json.dump({str(k): v for k, v in user2newid.items()}, open(os.path.join(CTR_PATH, "user2newid.json"), "w"))
    json.dump({str(k): v for k, v in item2newid.items()}, open(os.path.join(CTR_PATH, "item2newid.json"), "w"))

    split_time1 = 5
    train = interaction_ctr.loc[interaction_ctr.c_day_f <= split_time1].copy()
    val_test = interaction_ctr.loc[(interaction_ctr.c_day_f > split_time1)].copy()
    val_test.sort_values(by="time", inplace=True)

    session_order = []
    last_s = None
    for s in val_test.session_id:
        if s != last_s:
            session_order.append(s)
            last_s = s
    val = val_test.loc[val_test.session_id.isin(session_order[: len(session_order) // 2])].copy()
    test = val_test.loc[val_test.session_id.isin(session_order[len(session_order) // 2 :])].copy()

    train_u, train_i = set(train.user_id.unique()), set(train.item_id.unique())
    val_sel = val.loc[(val.user_id.isin(train_u)) & (val.item_id.isin(train_i))].copy()
    test_sel = test.loc[(test.user_id.isin(train_u)) & (test.item_id.isin(train_i))].copy()

    cols = ["user_id", "item_id", "time", "label", "c_hour_c", "c_weekday_c", "c_period_c", "c_day_f"]
    train[cols].to_csv(os.path.join(CTR_PATH, "train.csv"), sep="\t", index=False)
    val_sel[cols].to_csv(os.path.join(CTR_PATH, "dev.csv"), sep="\t", index=False)
    test_sel[cols].to_csv(os.path.join(CTR_PATH, "test.csv"), sep="\t", index=False)

    item_meta = pd.read_csv(os.path.join(RAW_PATH, "train", "news.tsv"), sep="\t", header=None, names=["news_id", "category", "subcategory", "title", "abstract", "url", "title_entity", "abstract_entity"])
    item_sel = item_meta.loc[item_meta.news_id.isin(interaction_ctr.news_id.unique())].copy()
    item_sel["item_id"] = item_sel.news_id.apply(lambda x: item2newid[x])
    category2id = dict(zip(sorted(item_sel.category.unique()), range(1, item_sel.category.nunique() + 1)))
    subcategory2id = dict(zip(sorted(item_sel.subcategory.unique()), range(1, item_sel.subcategory.nunique() + 1)))
    item_sel["i_category_c"] = item_sel["category"].apply(lambda x: category2id[x])
    item_sel["i_subcategory_c"] = item_sel["subcategory"].apply(lambda x: subcategory2id[x])
    item_sel[["item_id", "i_category_c", "i_subcategory_c"]].to_csv(os.path.join(CTR_PATH, "item_meta.csv"), sep="\t", index=False)
    print("CTR 数据已保存到", CTR_PATH)


def prepare_topk(df: pd.DataFrame) -> None:
    os.makedirs(TOPK_PATH, exist_ok=True)
    interaction_pos = df.loc[df.label == "1"].copy()
    interaction_pos.rename(
        columns={
            "hour": "c_hour_c",
            "weekday": "c_weekday_c",
            "period": "c_period_c",
            "day": "c_day_f",
            "user_id": "original_user_id",
        },
        inplace=True,
    )

    split_time1 = 5
    train = interaction_pos.loc[interaction_pos.c_day_f <= split_time1].copy()
    val_test = interaction_pos.loc[(interaction_pos.c_day_f > split_time1)].copy()
    val_test.sort_values(by="time", inplace=True)

    session_order = []
    last_s = None
    for s in val_test.session_id:
        if s != last_s:
            session_order.append(s)
            last_s = s
    val = val_test.loc[val_test.session_id.isin(session_order[: len(session_order) // 2])].copy()
    test = val_test.loc[val_test.session_id.isin(session_order[len(session_order) // 2 :])].copy()

    train_u, train_i = set(train.original_user_id.unique()), set(train.news_id.unique())
    val_sel = val.loc[(val.original_user_id.isin(train_u)) & (val.news_id.isin(train_i))].copy()
    test_sel = test.loc[(test.original_user_id.isin(train_u)) & (test.news_id.isin(train_i))].copy()

    all_df = pd.concat([train, val_sel, test_sel], axis=0)
    user2newid = dict(zip(sorted(all_df.original_user_id.unique()), range(1, all_df.original_user_id.nunique() + 1)))
    item2newid = dict(zip(sorted(all_df.news_id.unique()), range(1, all_df.news_id.nunique() + 1)))

    for df_part in [train, val_sel, test_sel]:
        df_part["user_id"] = df_part.original_user_id.apply(lambda x: user2newid[x])
        df_part["item_id"] = df_part["news_id"].apply(lambda x: item2newid[x])

    all_df["user_id"] = all_df.original_user_id.apply(lambda x: user2newid[x])
    all_df["item_id"] = all_df["news_id"].apply(lambda x: item2newid[x])

    json.dump({str(k): v for k, v in user2newid.items()}, open(os.path.join(TOPK_PATH, "user2newid.json"), "w"))
    json.dump({str(k): v for k, v in item2newid.items()}, open(os.path.join(TOPK_PATH, "item2newid.json"), "w"))

    def generate_negative(data_df: pd.DataFrame, all_items: np.ndarray, clicked_item_set: Dict[int, set], random_seed: int, neg_item_num: int = NEG_ITEMS):
        np.random.seed(random_seed)
        neg_items = np.random.choice(all_items, (len(data_df), neg_item_num))
        for i, uid in tqdm(enumerate(data_df["user_id"].values), desc="negatives"):
            user_clicked = clicked_item_set[uid]
            for j in range(len(neg_items[i])):
                while neg_items[i][j] in user_clicked | set(neg_items[i][:j]):
                    neg_items[i][j] = np.random.choice(all_items, 1)
        return neg_items.tolist()

    clicked_item_set: Dict[int, set] = {}
    for user_id, seq_df in all_df.groupby("user_id"):
        clicked_item_set[user_id] = set(seq_df["item_id"].values.tolist())
    all_items = all_df.item_id.unique()
    val_sel["neg_items"] = generate_negative(val_sel, all_items, clicked_item_set, random_seed=1)
    test_sel["neg_items"] = generate_negative(test_sel, all_items, clicked_item_set, random_seed=2)

    cols = ["user_id", "item_id", "time", "c_hour_c", "c_weekday_c", "c_period_c", "c_day_f"]
    train[cols].to_csv(os.path.join(TOPK_PATH, "train.csv"), sep="\t", index=False)
    val_sel[cols + ["neg_items"]].to_csv(os.path.join(TOPK_PATH, "dev.csv"), sep="\t", index=False)
    test_sel[cols + ["neg_items"]].to_csv(os.path.join(TOPK_PATH, "test.csv"), sep="\t", index=False)

    item_meta = pd.read_csv(os.path.join(RAW_PATH, "train", "news.tsv"), sep="\t", header=None, names=["news_id", "category", "subcategory", "title", "abstract", "url", "title_entity", "abstract_entity"])
    item_sel = item_meta.loc[item_meta.news_id.isin(all_df.news_id.unique())].copy()
    item_sel["item_id"] = item_sel.news_id.apply(lambda x: item2newid[x])
    category2id = dict(zip(sorted(item_sel.category.unique()), range(1, item_sel.category.nunique() + 1)))
    subcategory2id = dict(zip(sorted(item_sel.subcategory.unique()), range(1, item_sel.subcategory.nunique() + 1)))
    item_sel["i_category_c"] = item_sel["category"].apply(lambda x: category2id[x])
    item_sel["i_subcategory_c"] = item_sel["subcategory"].apply(lambda x: subcategory2id[x])
    item_sel[["item_id", "i_category_c", "i_subcategory_c"]].to_csv(os.path.join(TOPK_PATH, "item_meta.csv"), sep="\t", index=False)
    print("Top-k 数据已保存到", TOPK_PATH)


def main():
    print("=" * 50)
    print("MIND-large 数据处理")
    print("=" * 50)

    if not ensure_archives_ready():
        return
    if not unzip_archives():
        return

    interactions, user_freq, item_freq = load_interactions()
    if not interactions:
        return
    interactions = filter_5core(interactions, user_freq, item_freq)

    interaction_df = build_interaction_df(interactions)
    interaction_df.to_csv("interaction_5core.csv", index=False)

    prepare_ctr(interaction_df)
    prepare_topk(interaction_df)

    print("处理完成")


if __name__ == "__main__":
    main()
