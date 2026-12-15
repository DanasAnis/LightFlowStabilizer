#ifdef __APPLE__

#import <Cocoa/Cocoa.h>

#include <atomic>
#include <mutex>
#include <string>

@class LFProgressCancelTarget;

namespace lfstab {

struct MacProgressHandle {
    NSPanel* window{nil};
    NSTextField* label{nil};
    NSProgressIndicator* bar{nil};
    NSButton* cancelBtn{nil};
    LFProgressCancelTarget* cancelTarget{nil};
    std::atomic<bool> cancelled{false};
};

} // namespace lfstab

@interface LFProgressCancelTarget : NSObject
@property (nonatomic, assign) lfstab::MacProgressHandle* handle;
- (void)onCancel:(id)sender;
@end

@implementation LFProgressCancelTarget
- (void)onCancel:(id)sender {
    (void)sender;
    if (self.handle) {
        self.handle->cancelled.store(true);
    }
}
@end

namespace lfstab {

static void pumpMacMainEventsOnce() {
    if (![NSThread isMainThread] || NSApp == nil) return;
    @autoreleasepool {
        NSEvent* ev = nil;
        while ((ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                        untilDate:[NSDate distantPast]
                                           inMode:NSDefaultRunLoopMode
                                          dequeue:YES]) != nil) {
            [NSApp sendEvent:ev];
        }
        [NSApp updateWindows];
    }
}

void* macProgressStart(const std::string& title, const std::string& initialText) {
    if (NSApp == nil) return nullptr;
    auto* h = new MacProgressHandle();

    auto createUi = ^{
        @autoreleasepool {
            NSRect frame = NSMakeRect(0, 0, 440, 128);
            NSPanel* panel = [[NSPanel alloc]
                initWithContentRect:frame
                          styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskUtilityWindow)
                            backing:NSBackingStoreBuffered
                              defer:NO];
            [panel setTitle:[NSString stringWithUTF8String:title.c_str()]];
            [panel setFloatingPanel:YES];
            [panel setReleasedWhenClosed:NO];
            [panel setAppearance:[NSAppearance appearanceNamed:NSAppearanceNameDarkAqua]];

            // Position slightly below the mouse cursor on the active display (multi-monitor aware)
            NSPoint mouseLoc = [NSEvent mouseLocation];
            NSScreen* targetScreen = [NSScreen mainScreen];
            for (NSScreen* scr in [NSScreen screens]) {
                if (NSPointInRect(mouseLoc, [scr frame])) {
                    targetScreen = scr;
                    break;
                }
            }
            if (targetScreen) {
                NSRect vis = [targetScreen visibleFrame];
                NSRect wf = [panel frame];
                CGFloat x = mouseLoc.x - wf.size.width * 0.5;
                CGFloat y = mouseLoc.y - wf.size.height - 28.0;
                if (y < vis.origin.y + 12.0) {
                    y = mouseLoc.y + 24.0;
                }
                CGFloat minX = vis.origin.x + 12.0;
                CGFloat maxX = vis.origin.x + vis.size.width - wf.size.width - 12.0;
                CGFloat minY = vis.origin.y + 12.0;
                CGFloat maxY = vis.origin.y + vis.size.height - wf.size.height - 12.0;
                if (maxX < minX) maxX = minX;
                if (maxY < minY) maxY = minY;
                if (x < minX) x = minX;
                if (x > maxX) x = maxX;
                if (y < minY) y = minY;
                if (y > maxY) y = maxY;
                [panel setFrameOrigin:NSMakePoint(x, y)];
            } else {
                [panel center];
            }

            NSView* content = [panel contentView];

            NSTextField* lbl = [[NSTextField alloc] initWithFrame:NSMakeRect(18, 86, 404, 22)];
            [lbl setStringValue:[NSString stringWithUTF8String:initialText.c_str()]];
            [lbl setBezeled:NO];
            [lbl setDrawsBackground:NO];
            [lbl setEditable:NO];
            [lbl setSelectable:NO];
            [lbl setFont:[NSFont systemFontOfSize:13.0]];
            [content addSubview:lbl];

            NSProgressIndicator* bar = [[NSProgressIndicator alloc] initWithFrame:NSMakeRect(18, 56, 404, 20)];
            [bar setIndeterminate:NO];
            [bar setMinValue:0.0];
            [bar setMaxValue:100.0];
            [bar setDoubleValue:0.0];
            [bar setStyle:NSProgressIndicatorStyleBar];
            [content addSubview:bar];

            LFProgressCancelTarget* target = [[LFProgressCancelTarget alloc] init];
            target.handle = h;

            NSButton* btn = [[NSButton alloc] initWithFrame:NSMakeRect(334, 14, 88, 28)];
            [btn setTitle:@"Cancel"];
            [btn setBezelStyle:NSBezelStyleRounded];
            [btn setTarget:target];
            [btn setAction:@selector(onCancel:)];
            [content addSubview:btn];

            h->window = panel;
            h->label = lbl;
            h->bar = bar;
            h->cancelBtn = btn;
            h->cancelTarget = target;

            [panel makeKeyAndOrderFront:nil];
        }
    };

    if ([NSThread isMainThread]) {
        createUi();
        pumpMacMainEventsOnce();
    } else {
        dispatch_sync(dispatch_get_main_queue(), createUi);
    }
    return h;
}

bool macProgressUpdate(void* rawHandle, int pct, const std::string& statusText) {
    auto* h = static_cast<MacProgressHandle*>(rawHandle);
    if (!h) return true;
    if (h->cancelled.load()) return false;

    auto updateUi = ^{
        @autoreleasepool {
            if (h->bar) {
                [h->bar setDoubleValue:static_cast<double>(pct)];
            }
            if (h->label) {
                [h->label setStringValue:[NSString stringWithUTF8String:statusText.c_str()]];
            }
        }
    };

    if ([NSThread isMainThread]) {
        updateUi();
        pumpMacMainEventsOnce();
    } else {
        dispatch_async(dispatch_get_main_queue(), updateUi);
    }

    return !h->cancelled.load();
}

void macProgressFinish(void* rawHandle) {
    auto* h = static_cast<MacProgressHandle*>(rawHandle);
    if (!h) return;

    auto closeUi = ^{
        @autoreleasepool {
            if (h->window) {
                [h->window orderOut:nil];
                [h->window close];
                h->window = nil;
            }
        }
    };

    if ([NSThread isMainThread]) {
        closeUi();
        pumpMacMainEventsOnce();
    } else {
        dispatch_sync(dispatch_get_main_queue(), closeUi);
    }
    delete h;
}

} // namespace lfstab

#endif // __APPLE__
