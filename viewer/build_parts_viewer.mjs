import esbuild from "../../04_3D_Assembly_Viewer/node_modules/esbuild/lib/main.js";
await esbuild.build({
  entryPoints: ["src/parts_inspector.js"],
  bundle: true,
  outfile: "parts_inspector.bundle.js",
  format: "iife",
  nodePaths: ["../../04_3D_Assembly_Viewer/node_modules"],
  minify: true,
});
console.log("Bundled parts_inspector.bundle.js OK");
