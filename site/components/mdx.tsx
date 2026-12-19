import {
  ImageZoom,
  type ImageZoomProps,
} from "fumadocs-ui/components/image-zoom";
import defaultMdxComponents from "fumadocs-ui/mdx";
import type { MDXComponents } from "mdx/types";
import type { StaticImageData } from "next/image";
import type { ImgHTMLAttributes } from "react";
import watch from "@/public/images/calibre-115.webp";
import atlas from "@/public/images/microstructure-atlas.webp";
import { Microstructures } from "./microstructures";
import { WatchScan } from "./watch-scan";

const MarkdownImage = defaultMdxComponents.img;

export function getMDXComponents(components?: MDXComponents) {
  return {
    ...defaultMdxComponents,
    img(props: ImgHTMLAttributes<HTMLImageElement>) {
      // Fumadocs imports local Markdown images as Next.js static images.
      const src = props.src as StaticImageData | string | undefined;
      if (typeof src === "object" && src.src === atlas.src)
        return <Microstructures />;
      if (typeof src === "object" && src.src === watch.src)
        return <WatchScan />;
      if (typeof src === "string" || typeof src === "object") {
        const { src: _src, ...rest } = props;
        return (
          <ImageZoom {...(rest as Omit<ImageZoomProps, "src">)} src={src} />
        );
      }
      return <MarkdownImage {...props} />;
    },
    ...components,
  } satisfies MDXComponents;
}

export const useMDXComponents = getMDXComponents;

declare global {
  type MDXProvidedComponents = ReturnType<typeof getMDXComponents>;
}
