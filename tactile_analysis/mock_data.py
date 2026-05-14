"""
生成模拟触觉数据，用于在没有真实传感器时验证代码流程。
运行：python mock_data.py --out_dir ./mock_demos --n_demos 20
"""

import json
import argparse
import numpy as np
from pathlib import Path


RNG = np.random.default_rng(42)
HZ  = 20      # 采样频率
DUR = 10      # 每条演示时长（秒）


def _gen_no_contact(n_frames):
    return RNG.uniform(0, 0.03, (n_frames, 12, 6)).astype(np.float32)


def _gen_contact(n_frames):
    base = RNG.uniform(0.5, 2.0, (12, 6)).astype(np.float32)
    noise = RNG.normal(0, 0.05, (n_frames, 12, 6)).astype(np.float32)
    return np.clip(base + noise, 0, None)


def _gen_slip(n_frames):
    """压力中心漂移 + 总压力波动"""
    arr = _gen_contact(n_frames)
    # 随机让接触区域在空间上漂移
    for t in range(n_frames):
        shift_r = int(t / n_frames * 4)
        arr[t] = np.roll(arr[t], shift_r, axis=0)
        arr[t] += RNG.normal(0, 0.2, (12, 6)).astype(np.float32)
    return np.clip(arr, 0, None)


def _gen_over_force(n_frames):
    """峰值压力很高"""
    arr = _gen_contact(n_frames)
    arr *= RNG.uniform(5, 8)
    return np.clip(arr, 0, None)


def generate_demo(demo_id: int, out_root: Path):
    demo_dir = out_root / f"demo_{demo_id:04d}"
    demo_dir.mkdir(parents=True, exist_ok=True)

    T  = HZ * DUR
    ts = np.linspace(0, DUR, T)

    # 随机分配四段
    seg_len = T // 4
    parts   = ["no_contact", "contact", "slip", "over_force"]
    RNG.shuffle(parts)

    thumb_seq = []
    index_seq = []
    events    = {"contact_start": [], "slip_start": [], "over_force": [], "release": []}

    t_cursor = 0.0
    for part in parts:
        n = seg_len
        if part == "no_contact":
            t_seg = _gen_no_contact(n)
        elif part == "contact":
            t_seg = _gen_contact(n)
            events["contact_start"].append(round(t_cursor, 3))
            events["release"].append(round(t_cursor + n / HZ, 3))
        elif part == "slip":
            t_seg = _gen_slip(n)
            events["contact_start"].append(round(t_cursor, 3))
            events["slip_start"].append(round(t_cursor, 3))
            events["release"].append(round(t_cursor + n / HZ, 3))
        else:  # over_force
            t_seg = _gen_over_force(n)
            events["contact_start"].append(round(t_cursor, 3))
            events["over_force"].append(round(t_cursor, 3))
            events["release"].append(round(t_cursor + n / HZ, 3))

        thumb_seq.append(t_seg)
        index_seq.append(t_seg * RNG.uniform(0.8, 1.2))  # 食指略有差异
        t_cursor += n / HZ

    thumb_arr = np.concatenate(thumb_seq, axis=0)[:T]
    index_arr = np.concatenate(index_seq, axis=0)[:T]

    np.savez(
        demo_dir / "tactile.npz",
        timestamp=ts,
        thumb_matrix=thumb_arr,
        index_matrix=index_arr,
    )
    with open(demo_dir / "events.json", "w") as f:
        json.dump(events, f, indent=2)
    with open(demo_dir / "meta.json", "w") as f:
        json.dump({
            "demo_id": f"demo_{demo_id:04d}",
            "task_name": "mock",
            "object_name": "test_object",
            "operator_id": "mock",
            "hand_type": "right",
            "sample_rate_raw": HZ,
            "sample_rate_aligned": HZ,
        }, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir",  type=str, default="./mock_demos")
    parser.add_argument("--n_demos",  type=int, default=20)
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    for i in range(args.n_demos):
        generate_demo(i, out_root)

    print(f"生成 {args.n_demos} 条模拟演示 -> {out_root}")


if __name__ == "__main__":
    main()
