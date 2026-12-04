"""Recognize the supplied reward screen before dismissing it once."""
import cv2
import numpy as np

BAG = (606, 535, 813, 663)
PROMPT = (619, 755, 825, 795)
BLANK = (1000, 720, 1200, 755)


class Settlement:
    def __init__(self, reference, scale, bag=BAG, prompt=PROMPT, blank=BLANK):
        self.reference = reference
        self.last_transform = None
        self.bag,self.prompt,self.blank = bag,prompt,blank
        left, top, right, bottom = self.bag
        template = cv2.cvtColor(reference[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
        self.templates = [(float(s), cv2.resize(template, None, fx=s, fy=s))
                          for s in sorted(scale*np.arange(.90,1.101,.02),key=lambda s:abs(s-scale))]

    def locate(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        best = None
        for scale, patch in self.templates:
            h, w = patch.shape
            if h > gray.shape[0] or w > gray.shape[1]:
                continue
            _, score, _, pos = cv2.minMaxLoc(cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED))
            if best is None or score > best[0]:
                best = (score, scale, pos, w, h)
            if score >= .985:
                break
        if best is None or best[0] < .90:
            raise ValueError('Reward bag not recognized')
        score, scale, (x, y), w, h = best
        left, top, right, bottom = self.bag
        actual = cv2.resize(frame[y:y+h, x:x+w], (right-left, bottom-top))
        if np.abs(actual.astype(float)-self.reference[top:bottom, left:right].astype(float)).mean() > 28:
            raise ValueError('Reward bag dimmed or covered')
        dx, dy = x-left*scale, y-top*scale

        def transform(box):
            a, b, c, d = box
            return tuple(round(v) for v in (a*scale+dx,b*scale+dy,c*scale+dx,d*scale+dy))

        x1, y1, x2, y2 = transform(self.prompt)
        if x1 < 0 or y1 < 0 or x2 > frame.shape[1] or y2 > frame.shape[0]:
            raise ValueError('Continue prompt outside screen')
        a, b, c, d = self.prompt
        prompt = cv2.cvtColor(self.reference[b:d,a:c], cv2.COLOR_BGR2GRAY)
        candidate = cv2.resize(gray[y1:y2,x1:x2], (c-a,d-b))
        prompt_score = float(cv2.matchTemplate(candidate,prompt,cv2.TM_CCOEFF_NORMED)[0,0])
        if not np.isfinite(prompt_score) or prompt_score < .82:
            raise ValueError('Continue prompt not recognized')
        blank = transform(self.blank)
        if blank[0] < 0 or blank[1] < 0 or blank[2] > frame.shape[1] or blank[3] > frame.shape[0]:
            raise ValueError('Dismiss area outside screen')
        self.last_transform = (scale,dx,dy)
        return blank, float(score)

    def bag_on_screen(self):
        scale,dx,dy = self.last_transform
        a,b,c,d = self.bag
        return tuple(round(v) for v in (a*scale+dx,b*scale+dy,c*scale+dx,d*scale+dy))


class MilestoneReward(Settlement):
    """The additional reward overlay on the challenge list at 3/6/9 wins."""
    def __init__(self,reference,scale):
        super().__init__(reference,scale,bag=(570,442,845,697),
                         prompt=(607,746,807,789),blank=(980,705,1160,738))

    def locate(self,frame):
        blank,score = super().locate(frame)
        scale,dx,dy = self.last_transform
        a,b,c,d = (630,80,772,119)
        x1,y1,x2,y2 = [round(v) for v in (a*scale+dx,b*scale+dy,c*scale+dx,d*scale+dy)]
        if x1 < 0 or y1 < 0 or x2 > frame.shape[1] or y2 > frame.shape[0]:
            raise ValueError('Milestone list header outside frame')
        template = cv2.resize(cv2.cvtColor(self.reference[b:d,a:c],cv2.COLOR_BGR2GRAY),
                              None,fx=scale,fy=scale)
        # Independent rounding of the bag and header can shift small text by a
        # pixel after scaling; search a tiny neighbourhood rather than stretch it.
        pad = max(2,round(3*scale))
        actual = cv2.cvtColor(frame[max(0,y1-pad):min(frame.shape[0],y2+pad),
                                   max(0,x1-pad):min(frame.shape[1],x2+pad)],cv2.COLOR_BGR2GRAY)
        _,result,_,_ = cv2.minMaxLoc(cv2.matchTemplate(actual,template,cv2.TM_CCOEFF_NORMED))
        if not np.isfinite(result) or result < .86:
            raise ValueError('Milestone reward is not on the challenge list')
        return blank,score
