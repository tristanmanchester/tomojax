import defaultMdxComponents from "fumadocs-ui/mdx";
import type { MDXComponents } from "mdx/types";
import type { StaticImageData } from "next/image";
import type { ImgHTMLAttributes } from "react";
import watch from "@/public/images/calibre-115.webp";
import { WatchScan } from "./watch-scan";

const MarkdownImage = defaultMdxComponents.img;

export function getMDXComponents(components?: MDXComponents) {
  return {
    ...defaultMdxComponents,
    img(props: ImgHTMLAttributes<HTMLImageElement>) {
      // Fumadocs imports local Markdown images as Next.js static images.
      const src = props.src as StaticImageData | string | undefined;
      if (typeof src === "object" && src.src === watch.src)
        return <WatchScan />;
      return <MarkdownImage {...props} />;
    },
    ...components,
  } satisfies MDXComponents;
}

export const useMDXComponents = getMDXComponents;

declare global {
  type MDXProvidedComponents = ReturnType<typeof getMDXComponents>;
}
