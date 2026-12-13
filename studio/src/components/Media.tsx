import type { VideoHTMLAttributes } from "react";
import { isGif, outputUrl, type Job } from "../engine";

/** A finished clip: a video, or a picture for a GIF export (a <video> can't play GIFs). */
export function Media({ job, ...props }: { job: Job } & VideoHTMLAttributes<HTMLVideoElement>) {
  const src = outputUrl(job.output!);
  return isGif(job) ? <img src={src} alt={job.request.prompt} className={props.className} /> : <video src={src} {...props} />;
}
