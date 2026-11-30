import React from 'react';
import { loadFont } from '@remotion/google-fonts/NotoSansJP';
import {
  AbsoluteFill,
  Audio,
  OffthreadVideo,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';
import { FocusBox, GenreType, PRVideoProps, SubtitleSegment } from './types';

const { fontFamily: notoSansJP } = loadFont('normal', {
  weights: ['500', '700', '900'],
  subsets: ['japanese', 'latin'],
});

interface GenreTheme {
  accentPrimary: string;
  accentSecondary: string;
  orbOne: string;
  orbTwo: string;
  emphasisBorder: string;
  emphasisGlow: string;
}

const GENRE_THEMES: Record<GenreType, GenreTheme> = {
  game: {
    accentPrimary: '#38bdf8',
    accentSecondary: '#a855f7',
    orbOne: 'rgba(56, 189, 248, 0.22)',
    orbTwo: 'rgba(168, 85, 247, 0.24)',
    emphasisBorder: 'rgba(56, 189, 248, 0.85)',
    emphasisGlow: '0 12px 42px rgba(56, 189, 248, 0.35)',
  },
  tool: {
    accentPrimary: '#818cf8',
    accentSecondary: '#38bdf8',
    orbOne: 'rgba(99, 102, 241, 0.24)',
    orbTwo: 'rgba(56, 189, 248, 0.18)',
    emphasisBorder: 'rgba(129, 140, 248, 0.85)',
    emphasisGlow: '0 12px 42px rgba(99, 102, 241, 0.35)',
  },
  diagnostic: {
    accentPrimary: '#f472b6',
    accentSecondary: '#818cf8',
    orbOne: 'rgba(244, 114, 182, 0.22)',
    orbTwo: 'rgba(99, 102, 241, 0.22)',
    emphasisBorder: 'rgba(244, 114, 182, 0.85)',
    emphasisGlow: '0 12px 42px rgba(244, 114, 182, 0.35)',
  },
};

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function resolveAssetUrl(src: string): string {
  const trimmed = src.trim();
  if (!trimmed) {
    return '';
  }
  if (/^https?:\/\//i.test(trimmed)) {
    return trimmed;
  }
  const normalized = trimmed.replace(/^\/+/, '');
  if (normalized.startsWith('assets/')) {
    return staticFile(normalized);
  }
  return staticFile(`assets/${normalized}`);
}

function computeZoomTransform(
  segment: SubtitleSegment | null,
  frame: number,
  fps: number,
): { scale: number; translateXPercent: number; translateYPercent: number } {
  if (!segment || !segment.zoom_target) {
    return { scale: 1, translateXPercent: 0, translateYPercent: 0 };
  }

  const focus: FocusBox = segment.zoom_target;
  const startFrame = Math.round(segment.start_sec * fps);
  const endFrame = Math.round(segment.end_sec * fps);
  const segDuration = Math.max(1, endFrame - startFrame);

  const enterProgress = spring({
    frame: Math.max(0, frame - startFrame),
    fps,
    config: { damping: 18, stiffness: 110, mass: 0.9 },
  });

  const exitLeadFrames = Math.min(12, Math.floor(segDuration / 3));
  const exitProgress =
    frame >= endFrame - exitLeadFrames
      ? interpolate(
          frame,
          [endFrame - exitLeadFrames, endFrame],
          [1, 0],
          { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' },
        )
      : 1;

  const strength = clamp(enterProgress * exitProgress, 0, 1);

  const boxSpan = Math.max(focus.width, focus.height, 0.18);
  const targetScale = clamp(0.55 / boxSpan, 1.15, 1.5);
  const currentScale = interpolate(strength, [0, 1], [1, targetScale]);

  const centerX = clamp(focus.x + focus.width / 2, 0, 1);
  const centerY = clamp(focus.y + focus.height / 2, 0, 1);

  // Prevent exposing empty space beyond the video frame edges
  const maxShiftPercent = ((currentScale - 1) / (2 * currentScale)) * 100;
  const rawShiftX = (0.5 - centerX) * 100;
  const rawShiftY = (0.5 - centerY) * 100;

  return {
    scale: currentScale,
    translateXPercent: clamp(rawShiftX, -maxShiftPercent, maxShiftPercent) * strength,
    translateYPercent: clamp(rawShiftY, -maxShiftPercent, maxShiftPercent) * strength,
  };
}

export const PRVideoComposition: React.FC<PRVideoProps> = ({
  app_title,
  genre,
  aspect_ratio,
  video_src,
  bgm_src,
  subtitles,
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const currentTimeSec = frame / fps;
  const isVertical = aspect_ratio === '9:16';
  const theme = GENRE_THEMES[genre] ?? GENRE_THEMES.tool;

  const activeSegment =
    subtitles.find(
      (seg) => currentTimeSec >= seg.start_sec && currentTimeSec < seg.end_sec,
    ) ?? null;

  // Subtle ambient background motion
  const bgProgress = frame / Math.max(1, durationInFrames);
  const orbOneX = interpolate(bgProgress, [0, 1], [-8, 10]);
  const orbOneY = interpolate(bgProgress, [0, 1], [-6, 8]);
  const orbTwoX = interpolate(bgProgress, [0, 1], [10, -8]);
  const orbTwoY = interpolate(bgProgress, [0, 1], [8, -6]);
  const gridOffset = (frame * 0.45) % 64;

  // Intro entrance for device frame
  const bezelEntrance = spring({
    frame,
    fps,
    config: { damping: 16, stiffness: 100, mass: 0.85 },
  });
  const bezelScale = interpolate(bezelEntrance, [0, 1], [0.95, 1]);
  const bezelOpacity = interpolate(bezelEntrance, [0, 1], [0, 1]);

  // Camera zoom/pan inside the device screen
  const { scale, translateXPercent, translateYPercent } = computeZoomTransform(
    activeSegment,
    frame,
    fps,
  );

  // Subtitle entrance/exit animation
  let subtitleOpacity = 0;
  let subtitleTranslateY = 22;
  let subtitleScale = 0.94;
  if (activeSegment) {
    const segStartFrame = Math.round(activeSegment.start_sec * fps);
    const segEndFrame = Math.round(activeSegment.end_sec * fps);
    const localFrame = Math.max(0, frame - segStartFrame);

    const enterSpring = spring({
      frame: localFrame,
      fps,
      config: activeSegment.emphasis
        ? { damping: 11, stiffness: 190, mass: 0.7 }
        : { damping: 18, stiffness: 140, mass: 0.8 },
    });

    const fadeOutFrames = Math.min(8, Math.max(2, Math.floor((segEndFrame - segStartFrame) / 4)));
    const exitFade = interpolate(
      frame,
      [segEndFrame - fadeOutFrames, segEndFrame],
      [1, 0],
      { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' },
    );

    subtitleOpacity = clamp(enterSpring, 0, 1) * exitFade;
    subtitleTranslateY = interpolate(enterSpring, [0, 1], [24, 0]);
    subtitleScale = activeSegment.emphasis
      ? interpolate(enterSpring, [0, 1], [0.84, 1.03])
      : interpolate(enterSpring, [0, 1], [0.96, 1]);
  }

  const resolvedVideoUrl = resolveAssetUrl(video_src);
  const resolvedBgmUrl = resolveAssetUrl(bgm_src);

  const fontStack = `${notoSansJP}, "Noto Sans JP", "Hiragino Kaku Gothic ProN", "Yu Gothic", sans-serif`;

  return (
    <AbsoluteFill
      style={{
        background: 'linear-gradient(135deg, #020617 0%, #0f172a 48%, #1e1b4b 100%)',
        fontFamily: fontStack,
        overflow: 'hidden',
        justifyContent: 'center',
        alignItems: 'center',
      }}
    >
      {/* Subtle animated gradient mesh orbs */}
      <div
        style={{
          position: 'absolute',
          width: isVertical ? 900 : 1100,
          height: isVertical ? 900 : 1100,
          borderRadius: '50%',
          background: `radial-gradient(circle, ${theme.orbOne} 0%, transparent 70%)`,
          top: '-22%',
          left: '-14%',
          transform: `translate(${orbOneX}%, ${orbOneY}%)`,
          filter: 'blur(36px)',
        }}
      />
      <div
        style={{
          position: 'absolute',
          width: isVertical ? 840 : 1050,
          height: isVertical ? 840 : 1050,
          borderRadius: '50%',
          background: `radial-gradient(circle, ${theme.orbTwo} 0%, transparent 70%)`,
          bottom: '-24%',
          right: '-14%',
          transform: `translate(${orbTwoX}%, ${orbTwoY}%)`,
          filter: 'blur(42px)',
        }}
      />

      {/* Subtle animated architectural grid overlay */}
      <div
        style={{
          position: 'absolute',
          inset: -64,
          backgroundImage:
            'linear-gradient(rgba(148, 163, 184, 0.06) 1px, transparent 1px), linear-gradient(90deg, rgba(148, 163, 184, 0.06) 1px, transparent 1px)',
          backgroundSize: '64px 64px',
          transform: `translate(${gridOffset}px, ${gridOffset}px)`,
          maskImage: 'radial-gradient(ellipse at center, black 35%, transparent 85%)',
          WebkitMaskImage:
            'radial-gradient(ellipse at center, black 35%, transparent 85%)',
        }}
      />

      {/* Stylized Device / Browser Bezel Container */}
      <div
        style={{
          position: 'relative',
          width: isVertical ? '90%' : '88%',
          height: isVertical ? '82%' : '84%',
          marginTop: isVertical ? -56 : -28,
          borderRadius: 24,
          backgroundColor: 'rgba(15, 23, 42, 0.88)',
          border: '1px solid rgba(255, 255, 255, 0.14)',
          boxShadow:
            '0 32px 90px rgba(0, 0, 0, 0.65), 0 0 0 1px rgba(148, 163, 184, 0.08) inset',
          overflow: 'hidden',
          display: 'flex',
          flexDirection: 'column',
          opacity: bezelOpacity,
          transform: `scale(${bezelScale})`,
        }}
      >
        {/* Top Window Bar */}
        <div
          style={{
            height: isVertical ? 54 : 46,
            padding: '0 22px',
            background:
              'linear-gradient(180deg, rgba(30, 41, 59, 0.92) 0%, rgba(15, 23, 42, 0.95) 100%)',
            borderBottom: '1px solid rgba(255, 255, 255, 0.09)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexShrink: 0,
          }}
        >
          <div style={{ display: 'flex', gap: 9, alignItems: 'center', width: 72 }}>
            <span
              style={{
                width: 12,
                height: 12,
                borderRadius: '50%',
                backgroundColor: '#f87171',
                opacity: 0.9,
              }}
            />
            <span
              style={{
                width: 12,
                height: 12,
                borderRadius: '50%',
                backgroundColor: '#fbbf24',
                opacity: 0.9,
              }}
            />
            <span
              style={{
                width: 12,
                height: 12,
                borderRadius: '50%',
                backgroundColor: '#34d399',
                opacity: 0.9,
              }}
            />
          </div>

          <div
            style={{
              flex: 1,
              textAlign: 'center',
              color: '#e2e8f0',
              fontSize: isVertical ? 22 : 18,
              fontWeight: 700,
              letterSpacing: '0.03em',
              whiteSpace: 'nowrap',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              padding: '0 16px',
            }}
          >
            {app_title}
          </div>

          <div style={{ width: 72 }} />
        </div>

        {/* Video Viewport with Spring Camera Zoom / Pan */}
        <div
          style={{
            position: 'relative',
            flex: 1,
            width: '100%',
            overflow: 'hidden',
            backgroundColor: '#020617',
          }}
        >
          {resolvedVideoUrl ? (
            <div
              style={{
                width: '100%',
                height: '100%',
                transformOrigin: '50% 50%',
                transform: `scale(${scale.toFixed(4)}) translate(${translateXPercent.toFixed(3)}%, ${translateYPercent.toFixed(3)}%)`,
                willChange: 'transform',
              }}
            >
              <OffthreadVideo
                src={resolvedVideoUrl}
                style={{
                  width: '100%',
                  height: '100%',
                  objectFit: 'cover',
                }}
              />
            </div>
          ) : (
            <div
              style={{
                width: '100%',
                height: '100%',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#94a3b8',
                fontSize: isVertical ? 30 : 26,
                fontWeight: 600,
              }}
            >
              {app_title}
            </div>
          )}
        </div>
      </div>

      {/* Bottom-Third Japanese Subtitle Pill Overlay */}
      {activeSegment && (
        <div
          style={{
            position: 'absolute',
            left: isVertical ? 48 : 110,
            right: isVertical ? 48 : 110,
            bottom: isVertical ? 140 : 54,
            display: 'flex',
            justifyContent: 'center',
            pointerEvents: 'none',
            opacity: subtitleOpacity,
            transform: `translateY(${subtitleTranslateY.toFixed(2)}px) scale(${subtitleScale.toFixed(4)})`,
          }}
        >
          <div
            style={{
              maxWidth: '100%',
              padding: activeSegment.emphasis
                ? isVertical
                  ? '24px 40px'
                  : '20px 42px'
                : isVertical
                  ? '18px 34px'
                  : '16px 34px',
              borderRadius: 9999,
              background: activeSegment.emphasis
                ? 'linear-gradient(135deg, rgba(15, 23, 42, 0.94) 0%, rgba(30, 27, 75, 0.94) 100%)'
                : 'rgba(2, 6, 23, 0.84)',
              border: activeSegment.emphasis
                ? `2px solid ${theme.emphasisBorder}`
                : '1px solid rgba(255, 255, 255, 0.18)',
              boxShadow: activeSegment.emphasis
                ? `${theme.emphasisGlow}, 0 18px 40px rgba(0, 0, 0, 0.55)`
                : '0 14px 36px rgba(0, 0, 0, 0.5)',
              backdropFilter: 'blur(12px)',
              WebkitBackdropFilter: 'blur(12px)',
            }}
          >
            <span
              style={{
                display: 'block',
                color: '#f8fafc',
                fontSize: activeSegment.emphasis
                  ? isVertical
                    ? 46
                    : 42
                  : isVertical
                    ? 38
                    : 34,
                fontWeight: activeSegment.emphasis ? 900 : 700,
                lineHeight: 1.35,
                letterSpacing: '0.02em',
                textAlign: 'center',
                textShadow: '0 2px 10px rgba(0, 0, 0, 0.45)',
              }}
            >
              {activeSegment.text}
            </span>
          </div>
        </div>
      )}

      {/* BGM Audio Track */}
      {resolvedBgmUrl ? <Audio src={resolvedBgmUrl} volume={0.35} /> : null}
    </AbsoluteFill>
  );
};
