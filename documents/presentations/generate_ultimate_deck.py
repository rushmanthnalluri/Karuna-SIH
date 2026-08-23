import os
import collections 
import collections.abc
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

def create_presentation():
    prs = Presentation()
    # Use widescreen 16:9 ratio
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    
    # Theme Colors
    TEAL = RGBColor(15, 118, 110)       # #0F766E - Brand Primary
    SLATE = RGBColor(30, 41, 59)        # #1E293B - Dark Text / Backgrounds
    AMBER = RGBColor(217, 119, 6)       # #D97706 - Warning / Highlight
    LIGHT_GRAY = RGBColor(248, 250, 252) # #F8FAFC - Slide Background
    WHITE = RGBColor(255, 255, 255)
    GRAY = RGBColor(100, 116, 139)
    
    # Helper: Set slide background color
    def set_slide_bg(slide, color):
        background = slide.background
        fill = background.fill
        fill.solid()
        fill.fore_color.rgb = color

    # Helper: Create text box with defaults
    def add_textbox(slide, left, top, width, height):
        txBox = slide.shapes.add_textbox(left, top, width, height)
        tf = txBox.text_frame
        tf.word_wrap = True
        tf.margin_top = Inches(0.05)
        tf.margin_bottom = Inches(0.05)
        tf.margin_left = Inches(0.05)
        tf.margin_right = Inches(0.05)
        return tf

    # Helper: Safely insert screenshot image if it exists
    def add_picture_safely(slide, path, left, top, width, height):
        if os.path.exists(path):
            try:
                slide.shapes.add_picture(path, left, top, width=width, height=height)
            except Exception as e:
                print(f"Error adding picture {os.path.basename(path)}: {e}")
        else:
            print(f"Image path not found: {path}")

    blank_slide_layout = prs.slide_layouts[6]
    
    # Base screenshots folder
    STITCH_DIR = r"c:\Karuna\Karuna_Full_Project\frontend\stitch_karu_animal_rescue_app"

    # ==========================================
    # SLIDE 1: Title Slide (Dark Theme)
    # ==========================================
    slide1 = prs.slides.add_slide(blank_slide_layout)
    set_slide_bg(slide1, SLATE)
    
    tf1 = add_textbox(slide1, Inches(1.0), Inches(1.5), Inches(11.3), Inches(4.5))
    
    p1 = tf1.paragraphs[0]
    p1.text = "KARUÑA"
    p1.font.size = Pt(64)
    p1.font.bold = True
    p1.font.color.rgb = TEAL
    p1.font.name = "Arial"
    
    p2 = tf1.add_paragraph()
    p2.text = "Digitalizing Veterinary Care & AI-Assisted Street Rescue"
    p2.font.size = Pt(28)
    p2.font.bold = True
    p2.font.color.rgb = WHITE
    p2.font.name = "Arial"
    p2.space_before = Pt(10)
    
    p3 = tf1.add_paragraph()
    p3.text = "Viksit Bharat 2047: Building Digital Public Infrastructure for One-Health & Automated First-Aid"
    p3.font.size = Pt(16)
    p3.font.color.rgb = AMBER
    p3.font.italic = True
    p3.font.name = "Arial"
    p3.space_before = Pt(15)
    
    p4 = tf1.add_paragraph()
    p4.text = "Presented to: SRG Group & Prof. Govind Suryakanth  |  KL University"
    p4.font.size = Pt(14)
    p4.font.color.rgb = GRAY
    p4.font.name = "Arial"
    p4.space_before = Pt(40)

    # Presenter Notes
    slide1.notes_slide.notes_text_frame.text = (
        "Good morning Professor Govind Suryakanth and members of the SRG committee. Today we present Karuna, "
        "a digital-first, AI-assisted street animal rescue and veterinary diagnostics platform. "
        "Aligned with India's Viksit Bharat 2047 vision, we aim to transition the highly fragmented veterinary and "
        "rescue sector into a unified Digital Public Infrastructure (DPI) for animal health, introducing "
        "real-time on-field ML diagnostics and automated first-aid recommendations to save critical animal lives."
    )

    # ==========================================
    # SLIDE 2: The Problem
    # ==========================================
    slide2 = prs.slides.add_slide(blank_slide_layout)
    set_slide_bg(slide2, LIGHT_GRAY)
    
    tf_title = add_textbox(slide2, Inches(1.0), Inches(0.5), Inches(11.3), Inches(1.0))
    p_title = tf_title.paragraphs[0]
    p_title.text = "The Zoonotic & Coordination Crisis on Indian Streets"
    p_title.font.size = Pt(28)
    p_title.font.bold = True
    p_title.font.color.rgb = SLATE
    p_title.font.name = "Arial"
    
    # Left Box
    tf_left = add_textbox(slide2, Inches(1.0), Inches(1.8), Inches(5.3), Inches(5.0))
    p_l1 = tf_left.paragraphs[0]
    p_l1.text = "1. Rescue Coordination Failures"
    p_l1.font.size = Pt(18)
    p_l1.font.bold = True
    p_l1.font.color.rgb = TEAL
    
    p_l2 = tf_left.add_paragraph()
    p_l2.text = (
        "• Response Latency: Manual dispatches currently take 4 to 24+ hours.\n"
        "• Effort Duplication: Same case reported multiple times, wasting resources.\n"
        "• No Intake History: Vets receive patients with zero trauma context."
    )
    p_l2.font.size = Pt(14)
    p_l2.font.color.rgb = SLATE
    p_l2.space_before = Pt(8)
    p_l2.space_after = Pt(20)
    
    p_l3 = tf_left.add_paragraph()
    p_l3.text = "2. Public Zoonotic Threats"
    p_l3.font.size = Pt(18)
    p_l3.font.bold = True
    p_l3.font.color.rgb = TEAL
    
    p_l4 = tf_left.add_paragraph()
    p_l4.text = (
        "• Unmanaged outbreaks (rabies, mange) threaten human populations.\n"
        "• Municipal corporations lack disease cluster mapping to plan vaccination."
    )
    p_l4.font.size = Pt(14)
    p_l4.font.color.rgb = SLATE
    p_l4.space_before = Pt(8)

    # Right Box
    tf_right = add_textbox(slide2, Inches(6.8), Inches(1.8), Inches(5.5), Inches(5.0))
    p_r1 = tf_right.paragraphs[0]
    p_r1.text = "3. The Pre-Clinical First-Aid Void"
    p_r1.font.size = Pt(18)
    p_r1.font.bold = True
    p_r1.font.color.rgb = TEAL
    
    p_r2 = tf_right.add_paragraph()
    p_r2.text = (
        "• Critical Hours Lost: Animals die on-site while dispatches are pending.\n"
        "• Bystander Helplessness: Citizens lack the knowledge to safely assist.\n"
        "• Zoonotic Exposure: High risk of contagion spread to untrained helpers."
    )
    p_r2.font.size = Pt(14)
    p_r2.font.color.rgb = SLATE
    p_r2.space_before = Pt(8)
    p_r2.space_after = Pt(20)
    
    p_r3 = tf_right.add_paragraph()
    p_r3.text = "4. Paper-based Vet Silos"
    p_r3.font.size = Pt(18)
    p_r3.font.bold = True
    p_r3.font.color.rgb = TEAL
    
    p_r4 = tf_right.add_paragraph()
    p_r4.text = (
        "• Vet clinics run in complete paper isolation.\n"
        "• Lack of synchronized health registries prevents active research."
    )
    p_r4.font.size = Pt(14)
    p_r4.font.color.rgb = SLATE
    p_r4.space_before = Pt(8)

    slide2.notes_slide.notes_text_frame.text = (
        "This slide covers the main coordination crisis, public zoonotic threats, paper-based silos, "
        "and the pre-clinical first-aid void. We identify that the first hours of rescue are critical, "
        "yet bystanders remain completely helpless without step-by-step guidance."
    )

    # ==========================================
    # SLIDE 3: The Connected Solution (Visual)
    # ==========================================
    slide3 = prs.slides.add_slide(blank_slide_layout)
    set_slide_bg(slide3, LIGHT_GRAY)
    
    tf_title = add_textbox(slide3, Inches(1.0), Inches(0.5), Inches(11.3), Inches(1.0))
    p_title = tf_title.paragraphs[0]
    p_title.text = "The Karuna Connected Ecosystem"
    p_title.font.size = Pt(28)
    p_title.font.bold = True
    p_title.font.color.rgb = SLATE
    
    # Left half: Text summary
    tf_left = add_textbox(slide3, Inches(1.0), Inches(1.8), Inches(6.0), Inches(5.0))
    p_l1 = tf_left.paragraphs[0]
    p_l1.text = "📱 Citizen Reporting"
    p_l1.font.size = Pt(16)
    p_l1.font.bold = True
    p_l1.font.color.rgb = TEAL
    p_l2 = tf_left.add_paragraph()
    p_l2.text = "Report cases with photos, auto-capture GPS coordinates, and view live dispatches."
    p_l2.font.size = Pt(13)
    p_l2.font.color.rgb = SLATE
    
    p_l3 = tf_left.add_paragraph()
    p_l3.text = "🏍️ Responder Routing"
    p_l3.font.size = Pt(16)
    p_l3.font.bold = True
    p_l3.font.color.rgb = TEAL
    p_l3.space_before = Pt(12)
    p_l4 = tf_left.add_paragraph()
    p_l4.text = "Auto-dispatch closest qualified volunteer using Google Maps navigation."
    p_l4.font.size = Pt(13)
    p_l4.font.color.rgb = SLATE

    p_l5 = tf_left.add_paragraph()
    p_l5.text = "🏢 NGO Web Dashboard"
    p_l5.font.size = Pt(16)
    p_l5.font.bold = True
    p_l5.font.color.rgb = TEAL
    p_l5.space_before = Pt(12)
    p_l6 = tf_left.add_paragraph()
    p_l6.text = "Monitor active rescue cases via real-time WebSocket connection screens."
    p_l6.font.size = Pt(13)
    p_l6.font.color.rgb = SLATE

    # Right half: Beautiful Overlapping Phone Mockups
    # Citizen Home
    add_picture_safely(slide3, os.path.join(STITCH_DIR, "citizen_home_screen", "screen.png"), 
                       Inches(7.4), Inches(1.8), Inches(2.5), Inches(4.8))
    # Volunteer Home
    add_picture_safely(slide3, os.path.join(STITCH_DIR, "volunteer_home", "screen.png"), 
                       Inches(10.2), Inches(1.8), Inches(2.5), Inches(4.8))

    slide3.notes_slide.notes_text_frame.text = (
        "Karuna bridges these gaps by digitalizing the entire rescue chain. "
        "Here you can see the actual screenshots of the Citizen App interface and the Volunteer Responder interface. "
        "The citizen app shows immediate active dispatches while the volunteer app receives automatic, GPS-routed cases."
    )

    # ==========================================
    # SLIDE 4: The First-Aid Solution (Visual)
    # ==========================================
    slide4 = prs.slides.add_slide(blank_slide_layout)
    set_slide_bg(slide4, LIGHT_GRAY)
    
    tf_title = add_textbox(slide4, Inches(1.0), Inches(0.5), Inches(11.3), Inches(1.0))
    p_title = tf_title.paragraphs[0]
    p_title.text = "Core Innovation: Pre-Clinical First-Aid & Therapeutics"
    p_title.font.size = Pt(28)
    p_title.font.bold = True
    p_title.font.color.rgb = SLATE
    
    # Left half: Text summary
    tf_left = add_textbox(slide4, Inches(1.0), Inches(1.8), Inches(6.0), Inches(5.0))
    p_l1 = tf_left.paragraphs[0]
    p_l1.text = "🏡 Immediate First-Aid Assistance"
    p_l1.font.size = Pt(16)
    p_l1.font.bold = True
    p_l1.font.color.rgb = TEAL
    p_l2 = tf_left.add_paragraph()
    p_l2.text = (
        "• Instantly displays species-specific first-aid and safety steps upon photo upload.\n"
        "• Flags contagious zoonotic risks (mange/scabies) to protect the public handler."
    )
    p_l2.font.size = Pt(13)
    p_l2.font.color.rgb = SLATE
    p_l2.space_before = Pt(4)
    
    p_l3 = tf_left.add_paragraph()
    p_l3.text = "💬 Sita AI Conversational Assistant"
    p_l3.font.size = Pt(16)
    p_l3.font.bold = True
    p_l3.font.color.rgb = TEAL
    p_l3.space_before = Pt(12)
    p_l4 = tf_left.add_paragraph()
    p_l4.text = "Interactive RAG voice chatbot that maps user inputs to clinical symptom matrices."
    p_l4.font.size = Pt(13)
    p_l4.font.color.rgb = SLATE

    p_l5 = tf_left.add_paragraph()
    p_l5.text = "💊 Deterministic Medicine Recommender (Rx)"
    p_l5.font.size = Pt(16)
    p_l5.font.bold = True
    p_l5.font.color.rgb = TEAL
    p_l5.space_before = Pt(12)
    p_l6 = tf_left.add_paragraph()
    p_l6.text = (
        "• Maps diagnosed disease directly to standard veterinary guidelines.\n"
        "• Blended displays (e.g. Dog (Canis lupus familiaris)) for veterinarians."
    )
    p_l6.font.size = Pt(13)
    p_l6.font.color.rgb = SLATE

    # Right half: Sita AI Chat Screen and First Aid Guide
    add_picture_safely(slide4, os.path.join(STITCH_DIR, "sita_ai_chat", "screen.png"), 
                       Inches(7.4), Inches(1.8), Inches(2.5), Inches(4.8))
    add_picture_safely(slide4, os.path.join(STITCH_DIR, "first_aid_guide", "screen.png"), 
                       Inches(10.2), Inches(1.8), Inches(2.5), Inches(4.8))

    slide4.notes_slide.notes_text_frame.text = (
        "Our main solution breakthrough is immediate pre-clinical first-aid. "
        "As shown in these interface screens, the user can chat in natural language with Sita AI "
        "to get instant treatment steps or read verified veterinary guidelines for bleeding and fractures."
    )

    # ==========================================
    # SLIDE 5: The AI Pipeline (Visual)
    # ==========================================
    slide5 = prs.slides.add_slide(blank_slide_layout)
    set_slide_bg(slide5, LIGHT_GRAY)
    
    tf_title = add_textbox(slide5, Inches(1.0), Inches(0.5), Inches(11.3), Inches(1.0))
    p_title = tf_title.paragraphs[0]
    p_title.text = "5-Model Unified AI Diagnostic Pipeline"
    p_title.font.size = Pt(28)
    p_title.font.bold = True
    p_title.font.color.rgb = SLATE
    
    # Left half: Text summary
    tf_left = add_textbox(slide5, Inches(1.0), Inches(1.8), Inches(6.0), Inches(5.0))
    p_l1 = tf_left.paragraphs[0]
    p_l1.text = "⚙️ Seamless Sequential Inference"
    p_l1.font.size = Pt(16)
    p_l1.font.bold = True
    p_l1.font.color.rgb = TEAL
    
    p_l2 = tf_left.add_paragraph()
    p_l2.text = (
        "• Model 1: YOLOv8 Species detector (Dog, Cat, Cow, Horse, Sheep, Bird).\n"
        "• Model 2: YOLOv8-cls Skin lesion scanner (86.2% Accuracy  |  7.6ms CPU latency).\n"
        "• Model 3: TF-IDF + Random Forest symptom text parser (70.0% Accuracy).\n"
        "• Model 4: Gradient Boosting emergency triage urgency (88.0% Accuracy).\n"
        "• Model 5: Canine clinical pain scale (89.0% Accuracy based on Glasgow GCPS).\n"
        "• Model 6: Random Forest clinical animal diagnosis (trained on 431 patient files)."
    )
    p_l2.font.size = Pt(13)
    p_l2.font.color.rgb = SLATE
    p_l2.space_before = Pt(8)

    # Right half: AI Triage flow and AI Training hub screens
    add_picture_safely(slide5, os.path.join(STITCH_DIR, "report_flow_ai_triage", "screen.png"), 
                       Inches(7.4), Inches(1.8), Inches(2.5), Inches(4.8))
    add_picture_safely(slide5, os.path.join(STITCH_DIR, "ai_training_hub", "screen.png"), 
                       Inches(10.2), Inches(1.8), Inches(2.5), Inches(4.8))

    slide5.notes_slide.notes_text_frame.text = (
        "For academics, we highlight our 5-Model Unified AI Pipeline. "
        "A single photo upload runs the YOLOv8 species and skin classifiers, extracts text symptoms, "
        "calculates emergency triage level, pain index, and diagnostic disease outcome."
    )

    # ==========================================
    # SLIDE 6: Production Tech Stack
    # ==========================================
    slide6 = prs.slides.add_slide(blank_slide_layout)
    set_slide_bg(slide6, LIGHT_GRAY)
    
    tf_title = add_textbox(slide6, Inches(1.0), Inches(0.5), Inches(11.3), Inches(1.0))
    p_title = tf_title.paragraphs[0]
    p_title.text = "Production Architecture & Tech Stack"
    p_title.font.size = Pt(28)
    p_title.font.bold = True
    p_title.font.color.rgb = SLATE
    
    tf_left = add_textbox(slide6, Inches(1.0), Inches(1.8), Inches(5.3), Inches(5.0))
    p_l1 = tf_left.paragraphs[0]
    p_l1.text = "🌐 Clean Multi-Tier Stack"
    p_l1.font.size = Pt(18)
    p_l1.font.bold = True
    p_l1.font.color.rgb = TEAL
    
    p_l2 = tf_left.add_paragraph()
    p_l2.text = (
        "• Mobile Client: Built in Flutter (Android/iOS) for zero-latency dispatches.\n"
        "• Web Dashboard: High-performance dashboard built in React + TypeScript.\n"
        "• Transactional Core: Spring Boot Java REST API + WebSockets push streams.\n"
        "• Local Orchestration: Entire container stack managed via Docker-Compose."
    )
    p_l2.font.size = Pt(13)
    p_l2.font.color.rgb = SLATE
    p_l2.space_before = Pt(8)
    p_l2.space_after = Pt(20)

    p_l3 = tf_left.add_paragraph()
    p_l3.text = "📍 Haversine-Based Dispatch Matching"
    p_l3.font.size = Pt(18)
    p_l3.font.bold = True
    p_l3.font.color.rgb = TEAL
    
    p_l4 = tf_left.add_paragraph()
    p_l4.text = (
        "• Computes spherical distance between reported GPS coordinates and online volunteers.\n"
        "• Volunteer active caseload penalty preventing responder burnout.\n"
        "• Professional skills alignment bonus for critical cases."
    )
    p_l4.font.size = Pt(13)
    p_l4.font.color.rgb = SLATE
    p_l4.space_before = Pt(8)

    tf_right = add_textbox(slide6, Inches(6.8), Inches(1.8), Inches(5.5), Inches(5.0))
    p_r1 = tf_right.paragraphs[0]
    p_r1.text = "🛢️ Hybrid Database Infrastructure"
    p_r1.font.size = Pt(18)
    p_r1.font.bold = True
    p_r1.font.color.rgb = TEAL
    
    p_r2 = tf_right.add_paragraph()
    p_r2.text = (
        "• Neon Serverless PostgreSQL: Relational database hosting structured user, case, and transaction profiles.\n"
        "• MongoDB Atlas: Scalable document store logging prediction histories, chatbot transcripts, and audit logs.\n"
        "• Flyway Migrations: Version-controlled database schema migrations (V999) ensure consistent database states."
    )
    p_r2.font.size = Pt(13)
    p_r2.font.color.rgb = SLATE
    p_r2.space_before = Pt(8)

    slide6.notes_slide.notes_text_frame.text = (
        "This slide covers our tech stack and data layout. "
        "We divide data between Neon PostgreSQL for relational transactions and MongoDB Atlas for unstructured logs, "
        "and route cases via a Haversine matching engine."
    )

    # ==========================================
    # SLIDE 7: Viksit Bharat 2047 (Visual)
    # ==========================================
    slide7 = prs.slides.add_slide(blank_slide_layout)
    set_slide_bg(slide7, SLATE)
    
    tf_title = add_textbox(slide7, Inches(1.0), Inches(0.5), Inches(11.3), Inches(1.0))
    p_title = tf_title.paragraphs[0]
    p_title.text = "Viksit Bharat 2047: Digitalizing Veterinary Health"
    p_title.font.size = Pt(28)
    p_title.font.bold = True
    p_title.font.color.rgb = TEAL
    
    # Left half: Text summary
    tf_left = add_textbox(slide7, Inches(1.0), Inches(1.8), Inches(6.0), Inches(5.0))
    p_l1 = tf_left.paragraphs[0]
    p_l1.text = "🏛️ DPI for One-Health & Zoonotic Control"
    p_l1.font.size = Pt(16)
    p_l1.font.bold = True
    p_l1.font.color.rgb = WHITE
    p_l2 = tf_left.add_paragraph()
    p_l2.text = (
        "• Replaces papervet logs with cloud patient records.\n"
        "• Maps active disease clusters (rabies, mange) dynamically using geocoded citizen reports.\n"
        "• Empowers municipal vaccination and ABC planning campaigns."
    )
    p_l2.font.size = Pt(13)
    p_l2.font.color.rgb = LIGHT_GRAY
    p_l2.space_before = Pt(4)
    
    p_l3 = tf_left.add_paragraph()
    p_l3.text = "🐾 Swine & Cattle Disease Support"
    p_l3.font.size = Pt(16)
    p_l3.font.bold = True
    p_l3.font.color.rgb = WHITE
    p_l3.space_before = Pt(12)
    p_l4 = tf_left.add_paragraph()
    p_l4.text = (
        "• Mapped diagnostics for Indian Zebu cattle (Bos indicus/taurus) and water buffalo (Bubalus bubalis).\n"
        "• Swine (Sus scrofa) disease models (like Swine Influenza) for agricultural support."
    )
    p_l4.font.size = Pt(13)
    p_l4.font.color.rgb = LIGHT_GRAY
    p_l4.space_before = Pt(4)

    p_l5 = tf_left.add_paragraph()
    p_l5.text = "🎯 Academic Validation & Copyright"
    p_l5.font.size = Pt(16)
    p_l5.font.bold = True
    p_l5.font.color.rgb = WHITE
    p_l5.space_before = Pt(12)
    p_l6 = tf_left.add_paragraph()
    p_l6.text = (
        "• Validated at TRL-4 (laboratory environment validation).\n"
        "• Filed Guntur MDIE Copyright (Diary No. LD-25633/2026-CO)."
    )
    p_l6.font.size = Pt(13)
    p_l6.font.color.rgb = LIGHT_GRAY
    p_l6.space_before = Pt(4)

    # Right half: Vet Dashboard Screen and Admin Case supervision
    add_picture_safely(slide7, os.path.join(STITCH_DIR, "vet_dashboard", "screen.png"), 
                       Inches(7.4), Inches(1.8), Inches(2.5), Inches(4.8))
    add_picture_safely(slide7, os.path.join(STITCH_DIR, "case_supervision_registry", "screen.png"), 
                       Inches(10.2), Inches(1.8), Inches(2.5), Inches(4.8))

    slide7.notes_slide.notes_text_frame.text = (
        "Lastly, we align with Viksit Bharat 2047. By digitalizing vet health profiles and case records, "
        "we create a Digital Public Infrastructure for One-Health. The screenshots display the Vet Dashboard "
        "and Case Supervision Registry which veterinarians and municipal officers use."
    )
    
    # Save the generated slide deck
    output_path = r"c:\Karuna\Karuna_Full_Project\Karuna_Ultimate_Showcase_Deck.pptx"
    prs.save(output_path)
    print("PowerPoint saved successfully!")

if __name__ == '__main__':
    create_presentation()
