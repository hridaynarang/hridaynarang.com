import { serif } from "@/app/writing/serif";

/** A centered display equation, set in the site's reading serif. */
export function Eq({ children }: { children: React.ReactNode }) {
  return (
    <div className={`${serif.className} overflow-x-auto py-1 text-center text-[17px] whitespace-nowrap`}>
      {children}
    </div>
  );
}

/** Inline math, e.g. a symbol inside a sentence. */
export function M({ children }: { children: React.ReactNode }) {
  return <span className={`${serif.className} text-[1.06em] italic`}>{children}</span>;
}
