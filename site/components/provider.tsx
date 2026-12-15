"use client";
import { RootProvider } from "fumadocs-ui/provider/next";
import { type ReactNode, useEffect } from "react";
import SearchDialog from "@/components/search";

export function Provider({ children }: { children: ReactNode }) {
  useEffect(() => {
    // The edge has already counted the campaign. Keep copied homepage links clean.
    if (
      location.pathname === "/" &&
      location.search ===
        "?utm_source=linkedin&utm_medium=social&utm_campaign=tomojax_v1"
    ) {
      history.replaceState(null, "", `/${location.hash}`);
    }
  }, []);

  return <RootProvider search={{ SearchDialog }}>{children}</RootProvider>;
}
