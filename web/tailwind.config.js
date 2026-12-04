/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        cyanTwin: "#22d3ee",
        amberSensor: "#f59e0b",
        comfortBlue: "#38bdf8",
        comfortGreen: "#22c55e",
        comfortAmber: "#f59e0b",
        comfortRed: "#ef4444",
        brakeGlow: "#ff3b30",
      },
      borderRadius: {
        panel: "12px",
      },
    },
  },
  plugins: [],
};
