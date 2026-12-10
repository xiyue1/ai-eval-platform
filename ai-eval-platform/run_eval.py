# ai-eval-platform/run_eval.py
"""评测平台入口：只做参数解析和依赖注入，逻辑全在 core/。"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path

# 把平级业务项目加入 sys.path
current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir.parent / "rag-knowledge-base"))
sys.path.append(str(current_dir.parent / "agent-test-trace"))
sys.path.append(str(current_dir.parent / "ticket-agent"))


def _load_env() -> None:
    """加载密钥到 os.environ，必须在 import evaluators 之前执行。

    查找顺序（先找到先用，override=False 不覆盖已存在的环境变量，
    因此 CI 里由 secrets 注入的值优先）：
      1. ai-eval-platform/.env
      2. ../rag-knowledge-base/.env
      3. ../ticket-agent/.env

    另外做一次别名映射：evaluators 里的 deepeval 裁判读的是 DEEPSEEK_API_KEY，
    而各业务项目的 .env 里叫 LLM_API_KEY，这里自动补齐，避免「明明配了 key
    却报 DeepSeek API key is empty」。
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        return

    for candidate in (
        current_dir / ".env",
        current_dir.parent / "rag-knowledge-base" / ".env",
        current_dir.parent / "ticket-agent" / ".env",
    ):
        if candidate.is_file():
            load_dotenv(candidate, override=False)

    # 别名：LLM_API_KEY -> DEEPSEEK_API_KEY（deepeval 裁判用）
    if not os.getenv("DEEPSEEK_API_KEY") and os.getenv("LLM_API_KEY"):
        os.environ["DEEPSEEK_API_KEY"] = os.environ["LLM_API_KEY"]


_load_env()

from core.runner import run
from evaluators.agent_eval import AgentEvaluator
from evaluators.rag_eval import RAGEvaluator


def build_agent():
    """构造 TicketAgent（含 memory db 隔离）。"""
    from agent.config import Settings, load_dotenv
    from agent.service import TicketAgent

    load_dotenv()
    settings = Settings.from_env()

    # 评测专用 memory db，每次跑前清空，防止跨用例记忆污染
    eval_db = "data/_eval_memory.db"
    Path(eval_db).unlink(missing_ok=True)
    settings = dataclasses.replace(settings, memory_db_path=eval_db)
    return TicketAgent(settings)


def _default_out(cases_path: str) -> str:
    """由 --cases 推导默认 --out，省去每次手输。

    规则：datasets/rag_cases.jsonl   -> reports/rag/report.json
          datasets/agent_cases.jsonl -> reports/agent/report.json
          datasets/commonset.jsonl   -> reports/commonset/report.json
    即：用例文件名去掉 _cases 后缀作为系统名，报告落到 reports/<系统名>/report.json，
    与 CI 里的路径保持一致。
    """
    stem = Path(cases_path).stem
    system = stem[:-6] if stem.endswith("_cases") else stem
    return str(current_dir / "reports" / system / "report.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", default=None, help="报告输出路径；不传则按 --cases 自动推导为 reports/<系统名>/report.json")
    ap.add_argument("--mode", choices=["explore", "deep", "regress"], default="regress")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-pass-rate", type=float, default=0.90)
    ap.add_argument("--no-block-on-regression", action="store_true",
                    help="只出报告，不因基线退化而失败（CI 里先出报告，再由 gate_check.py 判定）")
    ap.add_argument("--update-baseline", action="store_true", help="跑完后把本次报告写成基线（用于首次建立/升级基线）")
    args = ap.parse_args()

    # --out 未指定时按 --cases 推导，避免每次手输
    if not args.out:
        args.out = _default_out(args.cases)
        print("[INFO] --out 未指定，自动使用:", args.out)

    # 依赖注入：每个系统一个 evaluator 实例
    evaluators = {
        "rag": RAGEvaluator(),
        "agent": AgentEvaluator(build_agent()),
    }

    # 所有系统的零容忍分类取并集
    critical = set()
    for ev in evaluators.values():
        critical |= ev.critical_categories

    rc = run(
        cases_path=args.cases,
        out_path=args.out,
        evaluators=evaluators,
        mode=args.mode,
        baseline_path=args.baseline,
        dry_run=args.dry_run,
        critical_categories=critical,
        min_pass_rate=args.min_pass_rate,
        block_on_regression=not args.no_block_on_regression,
    )

    if args.update_baseline:
        import shutil
        # 基线默认与报告同目录（reports/rag/baseline.json、reports/agent/baseline.json），
        # 避免两个系统互相覆盖；也可用 --baseline 显式指定。
        if args.baseline:
            baseline_path = Path(args.baseline)
        else:
            baseline_path = Path(args.out).parent / "baseline.json"
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.out, baseline_path)
        print("[OK] baseline updated:", baseline_path)

    return rc


if __name__ == "__main__":
    sys.exit(main())
