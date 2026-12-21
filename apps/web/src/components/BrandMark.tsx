import type { SVGProps } from "react";

export function BrandMark({ className, ...props }: SVGProps<SVGSVGElement>) {
  return (
    <svg
      aria-hidden="true"
      className={className ? `brand-mark ${className}` : "brand-mark"}
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      {...props}
    >
      <rect x="2.5" y="2.5" width="8" height="8" rx="1" fill="currentColor" />
      <rect x="12" y="2.5" width="8" height="8" rx="1" stroke="currentColor" strokeWidth="1.5" />
      <rect x="21.5" y="2.5" width="8" height="8" rx="1" stroke="currentColor" strokeWidth="1.5" />
      <rect x="2.5" y="12" width="8" height="8" rx="1" stroke="currentColor" strokeWidth="1.5" />
      <path d="M12.75 15.25h4.5v4.5h-4.5z" fill="var(--accent, #c24729)" />
      <path d="M18.75 15.25h1.5v4.5h-1.5z" fill="currentColor" />
      <rect x="21.5" y="12" width="8" height="8" rx="1" stroke="currentColor" strokeWidth="1.5" />
      <rect x="2.5" y="21.5" width="8" height="8" rx="1" stroke="currentColor" strokeWidth="1.5" />
      <rect x="12" y="21.5" width="8" height="8" rx="1" stroke="currentColor" strokeWidth="1.5" />
      <rect x="21.5" y="21.5" width="8" height="8" rx="1" fill="currentColor" />
    </svg>
  );
}
