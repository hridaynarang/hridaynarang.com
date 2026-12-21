import { readFileSync } from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import Link from "next/link";
import { Frame } from "@/components/frame";

export const metadata: Metadata = {
  title: "train.py · tic-tac-toe · hriday narang",
  description: "The PyTorch training code for REINFORCE, A2C, PPO and GRPO on tic-tac-toe.",
};

const link = "underline decoration-faint/50 underline-offset-[3px] transition-colors hover:text-fg hover:decoration-fg";

export default function Code() {
  const source = readFileSync(path.join(process.cwd(), "scripts", "tictactoe", "train.py"), "utf8");

  return (
    <Frame active="projects">
      <article className="flex flex-col gap-8 px-6 py-10 sm:px-10">
        <Link href="/projects/tictactoe" className={`self-start font-mono text-[12px] tracking-wider text-faint uppercase ${link}`}>
          ← Tic-Tac-Toe
        </Link>

        <header className="flex flex-col gap-1.5">
          <h1 className="font-mono text-2xl font-medium tracking-tight">train.py</h1>
          <p className="font-mono text-[13px] tracking-wider text-faint uppercase">PyTorch</p>
          <p className="mt-2 text-[15px] leading-relaxed text-muted">
            All four methods in one file. They share the network, the games and the training loop, and differ only in the advantage function and the settings in <code className="font-mono text-[13px] text-fg">METHODS</code>.
          </p>
        </header>

        <pre className="overflow-x-auto border border-line px-4 py-4 font-mono text-[12px] leading-relaxed">
          <code>{source}</code>
        </pre>
      </article>
    </Frame>
  );
}
