import esbuild from "../../04_3D_Assembly_Viewer/node_modules/esbuild/lib/main.js";
await esbuild.build({
  entryPoints: ["src/viewer_v2.js"],
  bundle: true,
  outfile: "viewer_v2.bundle.js",
  format: "iife",
  nodePaths: ["../../04_3D_Assembly_Viewer/node_modules"],
  minify: true,
});
console.log("Bundled viewer_v2.bundle.js OK");
