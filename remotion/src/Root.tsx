import React from 'react';
import { CalculateMetadataFunction, Composition } from 'remotion';
import { PRVideoComposition } from './PRVideoComposition';
import { PRVideoProps } from './types';

const DEFAULT_PROPS_16_9: PRVideoProps = {
  app_title: 'Auto-PR Video Demo',
  genre: 'tool',
  aspect_ratio: '16:9',
  video_src: '',
  bgm_src: '',
  duration_sec: 10,
  fps: 30,
  subtitles: [
    {
      start_sec: 0.4,
      end_sec: 4.5,
      text: 'URLだけで魅力的なPR動画を自動生成',
      emphasis: false,
      zoom_target: null,
    },
    {
      start_sec: 4.8,
      end_sec: 9.6,
      text: '日本語字幕とBGMまでワンクリック完成！',
      emphasis: true,
      zoom_target: { x: 0.25, y: 0.25, width: 0.5, height: 0.5 },
    },
  ],
};

const DEFAULT_PROPS_9_16: PRVideoProps = {
  ...DEFAULT_PROPS_16_9,
  aspect_ratio: '9:16',
};

const calculatePRVideoMetadata: CalculateMetadataFunction<PRVideoProps> = ({
  props,
}) => {
  const fps = props.fps > 0 ? Math.round(props.fps) : 30;
  const durationSec = props.duration_sec > 0 ? props.duration_sec : 10;
  const isVertical = props.aspect_ratio === '9:16';

  return {
    durationInFrames: Math.max(1, Math.round(durationSec * fps)),
    fps,
    width: isVertical ? 1080 : 1920,
    height: isVertical ? 1920 : 1080,
  };
};

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="PRVideo"
        component={PRVideoComposition}
        durationInFrames={300}
        fps={30}
        width={1920}
        height={1080}
        defaultProps={DEFAULT_PROPS_16_9}
        calculateMetadata={calculatePRVideoMetadata}
      />
      <Composition
        id="PRVideo-16x9"
        component={PRVideoComposition}
        durationInFrames={300}
        fps={30}
        width={1920}
        height={1080}
        defaultProps={DEFAULT_PROPS_16_9}
        calculateMetadata={calculatePRVideoMetadata}
      />
      <Composition
        id="PRVideo-9x16"
        component={PRVideoComposition}
        durationInFrames={300}
        fps={30}
        width={1080}
        height={1920}
        defaultProps={DEFAULT_PROPS_9_16}
        calculateMetadata={calculatePRVideoMetadata}
      />
    </>
  );
};
