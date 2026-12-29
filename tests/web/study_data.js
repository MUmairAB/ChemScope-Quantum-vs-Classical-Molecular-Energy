// The checked study data, exactly as the page receives it from Python.
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const appFolder = fileURLToPath(new URL("../../app/", import.meta.url));
const response = JSON.parse(
  execFileSync(
    process.env.PYTHON || "python",
    ["-B", "-c", "import data_loader; print(data_loader.study_json())"],
    { cwd: appFolder, encoding: "utf8", env: { ...process.env, PYTHONIOENCODING: "utf-8" }, maxBuffer: 64e6 },
  ),
);
if (!response.ok) throw new Error(response.payload.error);

export const studyData = response.payload;
