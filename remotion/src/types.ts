export type GenreType = 'game' | 'tool' | 'diagnostic';
export type AspectRatioType = '16:9' | '9:16';

export interface FocusBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface SubtitleSegment {
  start_sec: number;
  end_sec: number;
  text: string;
  emphasis: boolean;
  zoom_target?: FocusBox | null;
}

export type PRVideoProps = {
  app_title: string;
  genre: GenreType;
  aspect_ratio: AspectRatioType;
  video_src: string;
  bgm_src: string;
  duration_sec: number;
  fps: number;
  subtitles: SubtitleSegment[];
};
