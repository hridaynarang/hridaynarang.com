import type { Metadata } from "next";
import Link from "next/link";
import { Frame } from "@/components/frame";

export const metadata: Metadata = {
  title: "projects · hriday narang",
};

const projects = [
  {
    href: "/projects/tictactoe",
    title: "Teaching an MLP tic-tac-toe with RL",
    blurb: "REINFORCE, A2C, PPO and GRPO on the same tiny network. Play each one at any point in training.",
  },
];

export default function Projects() {
  return (
    <Frame active="projects">
      <div className="px-6 py-10 sm:px-10">
        <h1 className="text-2xl font-medium tracking-tight">Projects</h1>
        <ul className="mt-6 flex flex-col gap-5">
          {projects.map((p) => (
            <li key={p.href}>
              <Link href={p.href} className="group flex flex-col gap-1">
                <span className="text-lg underline decoration-faint/50 underline-offset-4 transition-colors group-hover:decoration-fg">
                  {p.title}
                </span>
                <span className="text-[15px] text-muted">{p.blurb}</span>
              </Link>
            </li>
          ))}
        </ul>
      </div>
    </Frame>
  );
}
