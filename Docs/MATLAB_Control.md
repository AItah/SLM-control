# Donut Optimization דרך MATLAB

התמיכה ב־MATLAB היא תוספת למסלול המצלמה הקיים. היא מופעלת באמצעות
**MATLAB Control**, ליד **Camera Viewer**, ופותחת חלון נפרד בשם
**Donut Optimization - MATLAB Scan**. חלון האופטימיזציה המקורי, המצלמה
וההגדרות שלהם נשארו כפי שהיו.

MATLAB מבצע את הסריקות. Python מייצר את מסכות הפאזה, שולט ב־SLM,
מחשב את ציוני הדונאט ומחפש את הפרמטרים הטובים ביותר. אין צורך להעביר
ל־MATLAB את קוד יצירת המסכות או את האופטימיזציה.

## הפעלה בצד Python

1. מפעילים את האפליקציה כרגיל, למשל משורש הפרויקט:

   ```powershell
   .venv/Scripts/python.exe src/main.py
   ```

2. טוענים את פרמטרי ה־SLM ומבצעים **Connect SLM**.
3. מגדירים ב־Vortex Generator את אורך הגל, הכיול, ה־vortex והמסכה ההתחלתית,
   ומוודאים שהיא מוצגת ב־SLM. הסריקה ההתחלתית צריכה להתאים למסכה זו.
4. מסמנים **MATLAB Control**. השירות מאזין ב־**127.0.0.1:47625**.
5. מפעילים ב־MATLAB את הלקוח המתואר בהמשך. בחירת מרכז החור נעשית ב־MATLAB;
   השליחה של `start` מפעילה את תהליך הטיוב אוטומטית בפייתון.

אין תלויות Python חדשות להתקנה. משתמשים ב־NumPy, PySide6, Pillow ו־OpenCV
שכבר משמשים את האפליקציה, ובספריית התקשורת הסטנדרטית של Python.

אפשר להכין את קוד MATLAB במחשב אחר. **בזמן הניסוי MATLAB ופייתון צריכים
לרוץ על אותו מחשב**: השירות קשור ל־IPv4 loopback בלבד. השתמשו בכתובת
`127.0.0.1` במפורש. לקוח אחד מחובר בכל פעם.

## מחזור האופטימיזציה

1. MATLAB סורק ובוחר את מרכז ה־Dark spot במטריצה.
2. הוא שולח `start`: מטריצה, מרכז והגדרות אופציונליות.
3. Python שולח `started`, ואז מתחיל לעדכן מסכות.
4. לכל מסכה, Python ממתין להצלחה של **כתיבת המטריצה והחלפת slot התצוגה**
   דרך ה־SDK, ואז ממתין `settle_ms`.
5. Python שולח `acquire` עם `scan_id` ייחודי. רק כעת MATLAB מתחיל סריקה חדשה.
6. לאחר שהסריקה הושלמה, MATLAB שולח `scan` עם אותו `scan_id` והמטריצה החדשה.
7. Python מחשב ציון, עוקב אחר מרכז החור וממשיך בבדיקת הפרמטרים.
8. מתקבל `mode_finished` בסוף כל מצב, ו־`finished` בסיום כל המצבים.

הסריקה ההתחלתית משמשת לבחירה ולאתחול. גם המסכה הראשונה שנבדקת באופטימיזציה
מקבלת סריקה חדשה, משום שהמסכה/הפרמטרים הנבדקים עשויים להיות שונים.

סדר המצבים הוא `shift`, `shape`, `astig`, `coma`, `spher`.
הם מתחילים מהערכים הנוכחיים ב־Vortex Generator, בלי איפוס אוטומטי שלהם.
תיקוני Zernike מופעלים כאשר נבחרים `astig`, `coma` או `spher`.
החיפוש משתמש באותה יצירת מסכות ובאותה הערכת עלות של Donut Optimization,
עם חיפוש כיווני מוגבל במספר בדיקות ועצירה מפורשת בצעד המינימלי במסלול MATLAB.

בכל סוף מצב, המסכה הטובה ביותר שנמצאה נשלחת שוב ל־SLM. ערכי התיקון
מתעדכנים ב־Vortex Generator, ותוצרי המצב נשמרים בתיקייה ייחודית:

```text
out_mask/matlab_runs/<session_id>/
    shift.csv
    shift_best.bmp
    shift_result.json
    shape.csv
    shape_best.bmp
    shape_result.json
    ...
```

הודעות התוצאה מכילות גם את הנתיבים המלאים לקבצים. במצב `evaluation_limit`
מוחלת התוצאה הטובה ביותר שנמצאה במסגרת התקציב; זו אינה הבטחה להתכנסות.

## פורמט ההודעות ב־TCP — גרסה 1

TCP הוא זרם בתים. אין להניח שכל `read` או packet מכילים הודעה שלמה.
כל הודעה בנויה משלושה חלקים:

| חלק | פורמט |
| --- | --- |
| אורך כותרת | `uint32`, ארבעה בתים, little endian |
| כותרת | JSON מקודד UTF-8, באורך שצוין, ללא newline |
| תוכן | בדיוק `payload_bytes` בתים; אפס בהודעות ללא מטריצה |

אורך הכותרת מוגבל ל־64 KiB ותוכן ההודעה ל־128 MiB.
הודעות שליטה הן JSON קטן. המטריצות עוברות כבתים בינאריים, מחוץ ל־JSON.
השירות שולח `hello` עם `protocol_version: 1` מיד לאחר החיבור.

### מטריצות וקואורדינטות

| שדה | משמעות |
| --- | --- |
| `rows`, `cols` | מספר השורות והעמודות במטריצה |
| `dtype` | `uint8`, `uint16`, `single` או `double` |
| `order` | `F` עבור `A(:)` של MATLAB; אפשר גם `C` עבור סדר שורות |
| `payload_bytes` | `rows * cols * bytes_per_element` |
| `center_xy` | `[x, y]` = `[עמודה, שורה]`, מותרות גם קואורדינטות שבריות |
| `index_base` | ברירת המחדל `1`, בהתאם ל־MATLAB; אפשר לשלוח `0` |

הנתונים הבינאריים תמיד little endian. אין transpose, היפוך צירים או היפוך
תמונה אוטומטי. מרכז שנבחר על `imagesc(A)` באמצעות `ginput` מתאים ישירות
ל־`center_xy` עם `index_base: 1`.

המטריצות צריכות להכיל עוצמות סופיות ולא שליליות. סריקה קבועה לחלוטין
נדחית, משום שאין בה מידע שימושי לטיוב דונאט. לכל הסריקות באותו ניסוי
צריכים להיות אותם ממדים, כיוון צירים וקנה מידה כמו בסריקה ההתחלתית.
אין המרה ל־8 ביט לצורך חישוב הציון; מנגנון הניתוח המקורי מחשב ב־float32.

מדד המעגליות מניח מרווח פיזי שווה בין דגימות בצירי X ו־Y. אם המרווחים
שונים, יש לדגום מחדש ב־MATLAB לרשת ריבועית ולבחור את המרכז על המטריצה
שהתקבלה. יש להחיל אותו עיבוד גם על כל הסריקות הבאות.

### פקודות MATLAB → Python

| `type` | תוכן | תשובה |
| --- | --- | --- |
| `ping` | ללא מטריצה | `pong` |
| `status` | ללא מטריצה | `status`: מצב SLM, מצב ריצה ותוצאות שהושלמו |
| `start` | מטריצה התחלתית, `center_xy`, אפשרויות מהרשימה להלן | `started` או `error` |
| `scan` | המטריצה החדשה ו־`scan_id` מהבקשה | `accepted` או `error` |
| `scan_error` | `scan_id` ו־`message` כאשר הסריקה נכשלה | `accepted`, ואז עצירת הריצה |
| `cancel` | בקשת עצירה | `cancel_requested`, ואז `stopped` בסיום העצירה |
| `set_mask` | מטריצת `uint8` בגודל ה־SLM ו־`slot` אופציונלי | `mask_applied` אחרי הצלחת ה־SDK |

`set_mask` מאפשר גם שליטה ישירה במסכה מ־MATLAB, כשהאופטימיזציה אינה רצה.
הוא מקבל ערכי ההנעה של ה־SLM כ־`uint8`, כפי שמחזיר מחולל המסכות בפייתון;
הוא אינו ממיר פאזה ברדיאנים לערכי הנעה. `mask_applied` מאשר סיום פעולות
ה־SDK ואינו אישור למדידה אופטית של התייצבות. אין בו המתנת התייצבות נוספת.

אפשר לצרף `request_id` לכל פקודה; הוא יוחזר בתשובה הישירה אליה.
**אירועי `acquire` ותוצאות יכולים להשתלב בין תשובות לפקודות.**
לכן הלקוח צריך לקרוא הודעות בלולאה ולהחליט לפי `type`, ולא להניח שכל
הודעה הבאה היא תשובה לפקודה האחרונה. `accepted` מאשר קבלת סריקה, ו־`acquire`
הבא הוא האישור להתחיל את המדידה הבאה.

### אפשרויות `start`

לצורך הפעלה אוטומטית מספיק לשלוח את המטריצה ו־`center_xy`.
מומלץ להגדיר גם `radius_px` כדי לתחום את הדונאט במדויק.

| שדה | ברירת מחדל | משמעות |
| --- | --- | --- |
| `radius_px` | 90% מהמרחק הקטן ביותר מהמרכז לשולי התמונה | רדיוס אזור הניתוח; לפחות 3 פיקסלים וכל המעגל בתוך המטריצה |
| `modes` | כל חמשת המצבים | מערך של שמות המצבים; הסדר בפועל קבוע כמפורט לעיל |
| `slot` | `0` | slot לתמונות האופטימיזציה, בטווח 0–15 |
| `settle_ms` | `100` | המתנה אחרי הצלחת ה־SDK ולפני `acquire`; בטווח 0–10000 ms |
| `scan_timeout_s` | `300` | זמן מרבי לסריקה אחת, אחרי שליחת `acquire` |
| `max_evaluations` | `200` | תקציב בדיקות מרבי **לכל מצב** |
| `pixel_size_um` | `1` | מרווח דגימה פיזי, עבור תצוגת הניתוח |
| `x_step`, `y_step` | `0.05` | צעדים ראשוניים; mm להזחה, יחידות המקדמים ל־Zernike |
| `min_step` | `0.01` | סף הקטנת הצעד, בדומה להגדרה הקיימת |
| `shrink_factor` | `2` | גורם הקטנת הצעדים כשאין שיפור |
| `angles` | `10` | מספר כיווני חיפוש ודגימת הסימטריה |
| `alpha_step`, `beta_step` | `0.1` | צעדי תיקון הצורה |
| `rotation_step_deg` | `1` | צעד סיבוב לתיקון הצורה, במעלות |

ערכי `start` מוצגים בחלון MATLAB Scan ומגדירים את הריצה. הגדרות המצלמה
אינן נטענות לתוכו ואינן נדרסות על ידו. במהלך ריצה נמנעת הפעלה במקביל
של אופטימיזציית המצלמה ופעולות ידניות שעלולות להחליף את המסכה.

### אירועים Python → MATLAB

| `type` | משמעות |
| --- | --- |
| `hello` | החיבור הוקם; כולל `protocol_version` |
| `acquire` | הסריקה הבאה מתבקשת; כולל `scan_id`, `session_id`, `mode`, `rows`, `cols` |
| `mode_finished` | מצב הושלם; כולל פרמטרים, ציון, סיבת עצירה וקובצי תוצאה |
| `finished` | כל המצבים הושלמו והמסכה הטובה האחרונה מוצגת |
| `stopped` | הריצה נעצרה; אפשר להתחיל ריצה חדשה אחרי הודעה זו |
| `failed` | שגיאת SDK, timeout או כשל באופטימיזציה; כולל `message` |
| `error` | פקודה או מטריצה לא תקינות; כולל `message` |

`dark_center_xy` בתוצאות הוא המרכז שהאלגוריתם עקב אחריו; הוא משתמש
בקואורדינטות Python עם `index_base: 0`. לצורך הצגה ב־MATLAB מוסיפים 1.
`center_xy` בתשובת `started` מוחזר בקואורדינטות MATLAB עם `index_base: 1`.

## דוגמה ללקוח MATLAB

הדוגמה מיועדת להעתקה למחשב שבו תכתוב את הצד של MATLAB.
יש לממש את **`acquireScan()`** באמצעות קוד הסריקה הקיים שלך. הפונקציה
חייבת לחזור רק כשהסריקה הסתיימה ולהחזיר מטריצת עוצמה דו־ממדית.

הדוגמה משתמשת בממשקים המתועדים של MathWorks:
[tcpclient](https://www.mathworks.com/help/matlab/ref/tcpclient.html),
[read](https://www.mathworks.com/help/matlab/ref/tcpclient.read.html),
[write](https://www.mathworks.com/help/matlab/ref/tcpclient.write.html),
[jsonencode](https://www.mathworks.com/help/matlab/ref/jsonencode.html)
ו־[jsondecode](https://www.mathworks.com/help/matlab/ref/jsondecode.html).

שמור את הדוגמה כקובץ פונקציה, למשל `runSlmOptimization.m`, עם פונקציות
העזר באותו קובץ. `acquireScan` היא הפונקציה שתספק בעצמך.

```matlab
function result = runSlmOptimization()
    % Python must already be running, connected to the SLM, with MATLAB Control on.
    t = tcpclient('127.0.0.1', 47625, 'Timeout', 30);
    t.ByteOrder = 'little-endian';
    hello = readFrame(t);
    assert(strcmp(hello.type, 'hello') && hello.protocol_version == 1);

    % Acquire under the current initial mask, then select the hole center.
    initialScan = double(acquireScan());
    figure;
    imagesc(initialScan);
    axis image;
    colormap gray;
    title('Select the dark spot center');
    [x, y] = ginput(1);

    h = struct('type', 'start', 'center_xy', [x, y], ...
               'index_base', 1, 'settle_ms', 100, ...
               'scan_timeout_s', 300, 'max_evaluations', 200);
    h.modes = {'shift', 'shape', 'astig', 'coma', 'spher'};
    % Recommended: set h.radius_px to the radius enclosing your donut.
    % h.radius_px = 25;
    % h.pixel_size_um = 0.02;  % Equal physical sampling in X and Y.
    sendMatrix(t, h, initialScan);

    result = [];
    while true
        m = readFrame(t);
        switch m.type
            case 'started'
                fprintf('Python started session %s\n', m.session_id);
            case 'acquire'
                % The requested mask is now applied and settle_ms has elapsed.
                try
                    scan = double(acquireScan());
                    assert(isequal(size(scan), [m.rows, m.cols]), ...
                           'Scan dimensions changed during optimization.');
                    reply = struct('type', 'scan', 'scan_id', m.scan_id);
                    sendMatrix(t, reply, scan);
                catch scanFailure
                    sendFrame(t, struct('type', 'scan_error', ...
                        'scan_id', m.scan_id, 'message', scanFailure.message));
                end
            case 'accepted'
                % Continue reading; the next acquire may arrive immediately.
            case 'mode_finished'
                fprintf('%s: cost=%g, reason=%s\n', m.mode, m.cost, m.reason);
            case 'finished'
                result = m;
                disp(m.parameters);
                return;
            case 'stopped'
                error('SLM:Stopped', '%s', m.message);
            case {'failed', 'error'}
                error('SLM:RemoteError', '%s', m.message);
            otherwise
                error('SLM:UnexpectedMessage', 'Unexpected type: %s', m.type);
        end
    end
    % t is released on return/error, closing this function's connection.
end

function sendMatrix(t, header, A)
    assert(ismatrix(A) && isreal(A) && ~issparse(A), 'Expected a real full 2D matrix.');
    switch class(A)
        case 'uint8',  header.dtype = 'uint8';
        case 'uint16', header.dtype = 'uint16';
        case 'single', header.dtype = 'single';
        case 'double', header.dtype = 'double';
        otherwise, error('Unsupported matrix type: %s', class(A));
    end
    header.rows = size(A, 1);
    header.cols = size(A, 2);
    header.order = 'F';
    [~, ~, endian] = computer;
    if endian == 'B'
        A = swapbytes(A);
    end
    payload = typecast(A(:), 'uint8');
    sendFrame(t, header, payload);
end

function sendFrame(t, header, payload)
    if nargin < 3
        payload = uint8([]);
    end
    header.payload_bytes = numel(payload);
    encoded = unicode2native(jsonencode(header), 'UTF-8');
    assert(numel(encoded) <= 65536 && numel(payload) <= 134217728, ...
           'Message exceeds protocol limits.');
    write(t, uint32(numel(encoded)), 'uint32');
    write(t, uint8(encoded), 'uint8');
    if ~isempty(payload)
        write(t, payload, 'uint8');
    end
end

function [header, payload] = readFrame(t)
    n = read(t, 1, 'uint32');
    assert(numel(n) == 1 && n > 0 && n <= 65536, 'Invalid header length / read timeout.');
    encoded = read(t, double(n), 'uint8');
    assert(numel(encoded) == double(n), 'Incomplete header / read timeout.');
    header = jsondecode(native2unicode(encoded(:).', 'UTF-8'));
    assert(isfield(header, 'payload_bytes'), 'Missing payload_bytes.');
    count = double(header.payload_bytes);
    assert(isscalar(count) && isfinite(count) && count >= 0 && ...
           count == fix(count) && count <= 134217728, 'Invalid payload length.');
    payload = uint8([]);
    if count > 0
        payload = read(t, count, 'uint8');
        assert(numel(payload) == count, 'Incomplete payload / read timeout.');
    end
end
```

אין צורך לשמור את החיבור במהלך הזמן שבו המשתמש בוחר מרכז. אפשר גם
לבצע את הסריקה והבחירה לפני יצירת `tcpclient`.

ה־`Timeout` של MATLAB מגביל המתנה לנתונים ב־TCP. הוא נפרד מ־`scan_timeout_s`
של Python, שמגביל את משך המדידה. בדוגמה MATLAB מבצע את המדידה באופן
סינכרוני בזמן שפייתון ממתין לתוצאה, ואז חוזר לקרוא הודעות.

## עצירה, ניתוק ותזמון

- כפתור **Stop** בחלון MATLAB Scan או הודעת `cancel` עוצרים את החיפוש.
- ביטול ה־checkbox מפסיק את השירות ואת הריצה שלו. ניתוק TCP עוצר ריצה פעילה.
- בסיום עצירה, לא מוחלת מסכה חדשה אוטומטית; המסכה האחרונה שהוחלה נשארת ב־SLM.
- יש להמתין ל־`stopped`, `failed` או `finished` לפני `start` נוסף באותו חיבור.
- מזהה סריקה שגוי, כפול או ישן נדחה. אין שימוש ב"סריקה האחרונה הזמינה".
- קצב של 30–60 עדכוני מסכה בשנייה הוא יעד שיש לבדוק על החומרה; השירות
  משתמש בחיבור קבוע ובתוכן בינארי. מחזור האופטימיזציה כולל גם יצירת מסכה,
  פעולות SDK, התייצבות, סריקה וניתוח. אין התחייבות שקצב המחזור הכולל יהיה כזה.
- `settle_ms` במסלול MATLAB יכול להיות אפס. ההמתנה המינימלית של שתי שניות
  במסלול המצלמה המקורי נשארה ללא שינוי.
- חזרת ה־SDK אינה מודדת התייצבות אופטית. יש לבחור `settle_ms` שמתאים
  ל־SLM ולניסוי שלך לפני ביצוע מדידות.

## בדיקות בצד Python

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_matlab_control.py -v
```

הבדיקות משתמשות ב־Qt ללא מסך, לקוח TCP בפייתון ו־SDK מדומה.
הן אינן פונות לחומרת ה־SLM ואינן מפעילות MATLAB. נדרש ניסוי משולב
עם הסורק וה־SLM האמיתיים כדי לאמת תזמון, קנה מידה ואיכות אופטית.
