import { useEffect, useRef } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";

export function Formula({ tex, display = true }: { tex: string; display?: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!ref.current) return;
    katex.render(tex, ref.current, { throwOnError: false, displayMode: display });
  }, [tex, display]);
  return <div className={display ? "formula-block" : "formula-inline"} ref={ref} />;
}
