import { readFileSync } from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Frame } from "@/components/frame";
import { getMethod, methods } from "@/lib/tictactoe-methods";

export const dynamicParams = false;

export function generateStaticParams() {
  return methods.map((m) => ({ method: m.slug }));
}

export async function generateMetadata({
  params,
}: {
  params: Promise<{ method: string }>;
}): Promise<Metadata> {
  const m = getMethod((await params).method);
  if (!m) return {};
  return {
    title: `${m.name} · tic-tac-toe · hriday narang`,
    description: `${m.name} on tic-tac-toe: ${m.summary}`,
  };
}

/** Win rates at each saved checkpoint, read from the trained models at build time. */
function results(slug: string): [number, number][] {
  const file = path.join(process.cwd(), "public", "tictactoe", "models.json");
  const data = JSON.parse(readFileSync(file, "utf8"));
  const curve: [number, number][] = data.methods[slug].curve;
  return data.checkpoints.map((g: number) => [g, curve.find(([x]) => x === g)?.[1] ?? 0]);
}

const fmt = (g: number) => (g === 0 ? "0" : `${Math.round(g / 1024)}k`);
const link = "underline decoration-faint/50 underline-offset-[3px] transition-colors hover:text-fg hover:decoration-fg";

export default async function MethodPage({
  params,
}: {
  params: Promise<{ method: string }>;
}) {
  const m = getMethod((await params).method);
  if (!m) notFound();

  const i = methods.indexOf(m);
  const prev = methods[i - 1];
  const next = methods[i + 1];

  return (
    <Frame active="projects">
      <article className="flex flex-col gap-8 px-6 py-10 sm:px-10">
        <Link href="/projects/tictactoe" className={`self-start font-mono text-[12px] tracking-wider text-faint uppercase ${link}`}>
          ← Tic-Tac-Toe
        </Link>

        <header className="flex flex-col gap-1.5">
          <h1 className="text-2xl font-medium tracking-tight">{m.name}</h1>
          <p className="font-mono text-[13px] tracking-wider text-faint uppercase">{m.full}</p>
        </header>

        <section className="flex flex-col gap-4 text-[15px] leading-relaxed text-muted">
          {m.body}
        </section>


        <section className="flex flex-col gap-3">
          <h2 className="font-mono text-[12px] tracking-wider text-faint uppercase">Win rate against a random player</h2>
          <div className="grid grid-cols-5 border-t border-line">
            {results(m.slug).map(([g, w]) => (
              <div key={g} className="flex flex-col gap-0.5 border-b border-line py-2">
                <span className="font-mono text-[11px] tracking-wider text-faint uppercase">{fmt(g)} games</span>
                <span className="text-[15px] tabular-nums">{Math.round(w * 100)}%</span>
              </div>
            ))}
          </div>
        </section>

        <section className="flex flex-col gap-3">
          <h2 className="font-mono text-[12px] tracking-wider text-faint uppercase">
            In{" "}
            <a
              href="https://github.com/hridaynarang/hridaynarang.com/blob/main/scripts/tictactoe/train.py"
              target="_blank"
              rel="noreferrer"
              className={link}
            >
              train.py
            </a>
          </h2>
          <pre className="overflow-x-auto border border-line px-4 py-3 font-mono text-[12px] leading-relaxed">
            <code>{m.code}</code>
          </pre>
        </section>

        <nav className="flex justify-between gap-4 border-t border-line pt-6 font-mono text-[12px] tracking-wider uppercase">
          {prev ? (
            <Link href={`/projects/tictactoe/${prev.slug}`} className={`text-faint ${link}`}>
              ← {prev.name}
            </Link>
          ) : (
            <span />
          )}
          {next && (
            <Link href={`/projects/tictactoe/${next.slug}`} className={`text-faint ${link}`}>
              {next.name} →
            </Link>
          )}
        </nav>
      </article>
    </Frame>
  );
}
