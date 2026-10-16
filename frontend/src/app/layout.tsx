import type { Metadata } from "next";
import "./globals.css";
import "./lab.css";
import "./lab-extra.css";

export const metadata: Metadata = {
  title: "QuantLab AI | Paper Trading",
  description: "Laboratorio educativo de decisiones automatizadas con capital virtual",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="es"><body>{children}</body></html>;
}
